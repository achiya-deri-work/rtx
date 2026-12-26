"""Trained-model quality on independent held-out targets with offline NVFP4 packing."""

import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

import rtx

from . import eden_weight_fit as fit
from . import trained_eden_inference as exp
from .profile_inference_session import elapsed

MODES = ("nv", "mx", "linear_bf16", "bf16", "search", "calibrated")
CALIBRATION = 8


def source():
    h = sha256()
    for module in (fit, exp):
        h.update(Path(module.__file__).read_bytes())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()


def cache_signature(root):
    return {
        str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("observations.jsonl"))
    }


def collect(packed, batches):
    samples = [[] for _ in exp.targets(packed)]
    handles = [
        mod.register_forward_pre_hook(
            lambda layer, args, parts=parts: parts.append(
                args[0].reshape(-1, 512).contiguous()
            )
        )
        for mod, parts in zip(exp.targets(packed), samples, strict=True)
    ]
    try:
        for t in batches:
            packed(t[:, :-1].contiguous())
    finally:
        for h in handles:
            h.remove()
    return [torch.cat(parts) for parts in samples]


def change(model, packed, xs):
    updated = deepcopy(packed)
    for i, (linear, layer) in enumerate(
        zip(exp.targets(model), exp.targets(updated), strict=True)
    ):
        q, s = fit.fit(linear.weight, layer.q, layer.s, None if xs is None else xs[i])
        layer.q.copy_(q)
        layer.s.copy_(s)
    if exp.memory(updated) != exp.memory(packed):
        raise ValueError("Changed storage")
    return updated


def score(fn, batches):
    values = []
    for t in batches:
        logits = fn(t[:, :-1].contiguous()).flatten(0, 1).float()
        labels = t[:, 1:].reshape(-1)
        values.append(
            torch.stack(
                (
                    F.cross_entropy(logits, labels),
                    (logits.argmax(1) == labels).float().mean(),
                )
            )
        )
    scores = torch.stack(values)
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite logits or loss")
    loss, acc = scores.mean(0).tolist()
    return {"loss": loss, "accuracy": acc, "batches": scores.tolist()}


def probe(model, models, xs):
    rows = []
    for i, (src, x) in enumerate(zip(exp.targets(model), xs, strict=True)):
        ref = x.float() @ src.weight.float().T
        for mode in ("nv", "mx", "search", "calibrated"):
            layer = list(exp.targets(models[mode]))[i]
            y = layer(x)
            if mode != "mx":
                a, b, f = fit._fixed_operand(x, False)
                z = fit.decode(a, b, f[0]).float()
                w = fit.unpack(layer.q, layer.s)[0]
                expected = z @ w.T
                # FP32 accumulation order may affect the BF16 rounding boundary.
                if (y.float() - expected).norm() > 0.004 * expected.norm():
                    raise ValueError("Decoded operands do not reproduce product")
            rows.append(
                {
                    "slot": i,
                    "mode": mode,
                    "error": (y.float() - ref).square().sum().item(),
                    "signal": ref.square().sum().item(),
                }
            )
    return rows


def setup(a, origin, session):
    model, ids, meta = exp.load(a.snapshots, 711 + a.shard, origin)
    cold = json.loads((a.out / f"setup{a.shard}.json").read_text())
    if (
        (origin == "base" and meta != cold["meta"])
        or [list(row) for row in exp.winners(a.cache)] != cold["winners"]
        or len(cold["winners"]) != 6
    ):
        raise ValueError("Wrong snapshot or cache")
    stats = {}
    models = {}
    for mode in MODES[:4]:
        packed, prep = elapsed(lambda m=mode: exp.prepare(session, model, m))
        models[mode] = packed
        stats[mode] = {"prepare_s": prep, "reload_s": []}
        for j, shape in enumerate(exp.SHAPES):
            t = exp.inputs(ids, shape)
            y, sec = elapsed(lambda p=packed, x=t: p(x))
            stats[mode]["reload_s"].append(sec)
            if (
                origin == "base"
                and mode in ("nv", "mx")
                and exp.signature(y) != cold["modes"][mode]["calls"][j]["hash"]
            ):
                raise ValueError("Reload changed logits")
    # Only training batches 0..7 contribute to the fit. Validation never enters it.
    inputs, seconds = elapsed(lambda: collect(models["nv"], ids[:CALIBRATION]))
    for mode, samples in (("search", None), ("calibrated", inputs)):
        models[mode], prep = elapsed(lambda x=samples: change(model, models["nv"], x))
        stats[mode] = {"extra_fit_s": prep}
    for mode, m in models.items():
        stats[mode]["bytes"] = exp.memory(m)
    return (
        models,
        ids,
        {
            "meta": meta,
            "stats": stats,
            "calibration_s": seconds,
            "calibration_tokens": CALIBRATION * 4096,
            "calibration_hash": exp.signature(ids[:CALIBRATION]),
        },
    )


def run(a):
    before = cache_signature(a.cache)
    results = []
    for origin in ("base", "mx"):
        with rtx.inference(cache_dir=a.cache, policy=exp.POLICY) as session:
            models, ids, doc = setup(a, origin, session)
            batches = ids[exp.snap.study.STEPS :]
            assert len(batches) == 16
            for mode, model in models.items():
                results_row = score(model, batches)
                doc["stats"][mode].update(results_row)
                print(
                    "QUALITY",
                    origin,
                    mode,
                    results_row["loss"],
                    results_row["accuracy"],
                    flush=True,
                )
            for mode, label in (
                ("bf16", "common"),
                ("nv" if origin == "base" else "mx", "native"),
            ):
                row = doc["meta"]["original"][label]
                if any(row[k] != doc["stats"][mode][k] for k in row):
                    raise ValueError(("Reference score changed", mode, row))
            doc["probe"] = probe(
                models["bf16"], models, collect(models["nv"], batches[:1])
            )
            results.append(doc)
            del models
    if before != cache_signature(a.cache):
        raise ValueError("Unexpected fresh observations")
    with (a.out / f"quality{a.shard}.json").open("x") as f:
        json.dump(
            {"runs": results, "source": source(), "observations": before},
            f,
            indent=2,
            allow_nan=False,
        )


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    with (
        exp.snap.saved.recipe(),
        torch.no_grad(),
        torch.cuda.stream(torch.cuda.Stream()),
        patch(
            "rtx.autotune.runtime.run_runtime_config_tuner",
            side_effect=AssertionError("Unexpected retune"),
        ),
    ):
        run(exp.arguments())
