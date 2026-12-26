"""Calibrate frozen SiTU weights using the same training-only batches as QKV and O."""

import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import torch

import rtx
from rtx import _frozen_situ as frozen
from rtx.models.decoder import situ_glu

from . import eden_weight_fit as fit
from . import evaluate_trained_eden as ev
from .profile_inference_session import elapsed

exp = ev.exp


def fit_buffer(w, q, s, outer, x, z):
    # Fit in the fixed projection units. The consumer retains its own outer scale.
    weight = w.float() * (fit.OUTER / outer)
    before, scales = fit.unpack(q, s)
    if (weight - before).norm() > 0.2 * weight.norm():
        raise ValueError("Unexpected frozen weight layout")
    decoded = before.clone()
    h, c = fit.metric_matrices(x, z, 0.03)
    for reverse in (False, True):
        fit.sweep(weight, decoded, scales, h, c, reverse=reverse)
    d = decoded - before
    change = (d * (d @ h - 2 * (weight @ c - before @ h))).sum(1)
    if not torch.isfinite(change).all() or change.max() > 1e-5:
        raise ValueError("Invalid update to frozen weights")
    data, scale = fit.pack_result(decoded, scales)
    q.copy_(data)
    s.copy_(scale)


def gate_inputs(shared, x):
    r, f = frozen._input_factors(x, shared.outer, False)
    q, s = frozen._prepare(x, [f[:1], r], "linear_native_row")
    z = fit.decode(q, s, 1.0).float() * f[0] * r[:, None]
    return q, s, r, f, z


def calibrate_layer(src, shared, x):
    # Gate and up are logically separate and interleave only in the packed buffer.
    w = src.gate_up_proj.weight
    gu = torch.stack(w.chunk(2), 1).flatten(0, 1)
    payload = [gate_inputs(shared, t) for t in x]
    z = torch.cat([p[-1] for p in payload])
    flat = x.flatten(0, 1)
    fit_buffer(gu, shared.g, shared.sg, shared.outer[0], flat.float(), z)
    packed = []
    for q, s, r, f, _ in payload:
        _, a, b = frozen._product(
            q, shared.g, s, shared.sg, f[:2], [r], "gate_tma_row", 16, save_pre=False
        )
        packed.append(fit.decode(a, b, f[2]).float())
    target = situ_glu(*(flat @ w.T).chunk(2, -1)).float()
    fit_buffer(
        src.down_proj.weight,
        shared.b,
        shared.sb,
        shared.outer[1],
        target,
        torch.cat(packed),
    )


def calibrate(src, nv, batches):
    updated = deepcopy(nv)
    parts = [[] for _ in nv.layers]
    hooks = [
        l.mlp.register_forward_pre_hook(
            lambda m, args, slot=slot: slot.append(
                args[0].reshape(-1, 512).contiguous()
            )
        )
        for l, slot in zip(nv.layers, parts, strict=True)
    ]
    try:
        for t in batches:
            nv(t[:, :-1].contiguous())
    finally:
        for h in hooks:
            h.remove()
    for layer, packed, x in zip(src.layers, updated.layers, parts, strict=True):
        calibrate_layer(layer.mlp, packed.mlp.shared, torch.stack(x))
    return updated


def dynamic(model):
    m = deepcopy(model)
    for layer in m.layers:
        a = layer.self_attn
        a.qkv_proj = exp.EdenProjection(a.qkv_proj.weight, gradient_policy="direct")
        a.out_proj = exp.EdenProjection(a.out_proj.weight, gradient_policy="direct")
        mlp = layer.mlp
        layer.mlp = exp.EdenSiTU(mlp.gate_up_proj.weight, mlp.down_proj.weight)
    return m.eval()


def compile_model(model):
    return torch.compile(
        model, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )


def run(a):
    reference = json.loads((a.out / f"quality{a.shard}.json").read_text())
    out = []
    for i, origin in enumerate(("base", "mx")):
        with rtx.inference(cache_dir=a.cache, policy=exp.POLICY) as session:
            models, ids, doc = ev.setup(a, origin, session)
            if (
                doc["meta"] != reference["runs"][i]["meta"]
                or doc["calibration_hash"] != reference["runs"][i]["calibration_hash"]
            ):
                raise ValueError("Different model or calibration tokens")
            batches = ids[exp.snap.study.STEPS :]
            nv = models["nv"]
            mlp, sec = elapsed(
                lambda m=models, n=nv, b=ids: calibrate(
                    m["bf16"], n, b[: ev.CALIBRATION]
                )
            )
            joint = deepcopy(models["calibrated"])
            for l, r in zip(joint.layers, mlp.layers, strict=True):
                l.mlp = r.mlp
            variants = {
                "nv": nv,
                "projections": models["calibrated"],
                "mlp": mlp,
                "joint": joint,
            }
            row = {"meta": doc["meta"], "mlp_fit_s": sec, "scores": {}}
            for name, m in variants.items():
                if exp.memory(m) != exp.memory(nv):
                    raise ValueError("Changed storage")
                pre = ev.score(m, batches)
                if name in ("nv", "projections"):
                    original = reference["runs"][i]["stats"][
                        "nv" if name == "nv" else "calibrated"
                    ]
                    if pre["batches"] != original["batches"]:
                        raise ValueError("Changed readout")
                torch.compiler.reset()
                fn = compile_model(m)
                post = ev.score(fn, batches)
                row["scores"][name] = {"eager": pre, "compiled": post}
                print("SCORED", origin, name, pre["loss"], post["loss"], flush=True)
            if i == 0:
                torch.compiler.reset()
                baseline = compile_model(dynamic(models["bf16"]))
                packed = compile_model(nv)
                checks = []
                for t in batches:
                    x = t[:, :-1].contiguous()
                    y = baseline(x)
                    o = packed(x)
                    checks.append(
                        {
                            "equal": torch.equal(y, o),
                            "relative": float(
                                (y.float() - o).norm() / y.float().norm()
                            ),
                        }
                    )
                row["compiled_dynamic"] = checks
                print("DYNAMIC", sum(r["equal"] for r in checks), flush=True)
            out.append(row)
    if ev.cache_signature(a.cache) != reference["observations"]:
        raise ValueError("Unexpected tuning")
    with (a.out / f"situ{a.shard}.json").open("x") as f:
        json.dump(
            {
                "runs": out,
                "source": ev.source(),
                "script": sha256(Path(__file__).read_bytes()).hexdigest(),
            },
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
    ):
        run(exp.arguments())
