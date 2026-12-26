"""Matched trained checkpoint probes for rotation, 4/6 and offline weight fitting."""

import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

import rtx
from rtx.experimental_situ_eden import _product

from . import eden_transfer as setup
from . import eden_transfer_rotate as rotate
from . import evaluate_trained_eden as ev

exp = setup.exp
saved = setup.saved
DRAWS = (31, 73, 111)


def source():
    h = sha256(ev.source().encode())
    for mod in (rotate, setup):
        h.update(Path(mod.__file__).read_bytes())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()


def collect(model, batches):
    samples = [[] for _ in exp.targets(model)]
    hooks = []
    for mod, values in zip(exp.targets(model), samples, strict=True):

        def collect_input(layer, inputs, values=values):
            x = inputs[0]
            values.append(x.reshape(-1, x.shape[-1]).contiguous())

        hooks.append(mod.register_forward_pre_hook(collect_input))
    try:
        for t in batches:
            model(t[:, :-1].contiguous())
    finally:
        for hook in hooks:
            hook.remove()
    return [torch.cat(values) for values in samples]


class Alternative(nn.Module):
    def __init__(self, source, packed, mask, rotated, both):
        super().__init__()
        w = source.weight
        self.rotated = rotated
        self.mask = mask
        self.both = both
        self.q, self.s = rotate.pack(w, mask, True, rotated, both)
        self.f = torch.tensor([2**-7, 2**-10], device=w.device)
        self.plan = packed._plans[(w.device, 8192)]
        if (
            not rotated
            and both
            and not (
                self.q.equal(packed.q)
                and self.s.view(torch.uint8).equal(packed.s.view(torch.uint8))
            )
        ):
            raise ValueError("Unrotated control weight mismatch")

    def forward(self, x):
        q, s = rotate.pack(
            x.view(-1, x.shape[-1]), self.mask, False, self.rotated, self.both
        )
        return _product(
            q, self.q, s, self.s, self.f, [], self.plan.tile, 16, self.plan.k128
        )[0].view(*x.shape[:-1], self.q.shape[0])


def replace(src, packed, draw, both):
    result = deepcopy(packed)
    rng = torch.Generator().manual_seed(draw)
    for a, b in zip(src.layers, result.layers, strict=True):
        for key in ("qkv_proj", "out_proj"):
            layer = getattr(a.self_attn, key)
            p = getattr(b.self_attn, key)
            mask = torch.randint(
                65536, (layer.weight.shape[1] // 16,), generator=rng, dtype=torch.int32
            ).cuda()
            setattr(b.self_attn, key, Alternative(layer, p, mask, draw != 0, both))
    return result


def route_score(fn, batches):
    layers = [layer.mlp for layer in fn.layers]
    routers = [
        m.moe.router if isinstance(m, setup.FlatPool) else m.router
        for m in layers
        if isinstance(m, (setup.FlatPool, setup.SparseSiTU))
    ]
    routes = []

    def record(mod, args, out):
        ids, _, inv = out
        routes.append((inv // ids.shape[1]).byte())

    hooks = [router.register_forward_hook(record) for router in routers]
    try:
        result = ev.score(fn, batches)
    finally:
        for h in hooks:
            h.remove()
    if not routes:
        return result, None
    return result, torch.stack(routes).view(len(batches), len(routers), 8192, 4)


def check(a, session, name, opt, seed):
    with torch.inference_mode(False), torch.no_grad():
        model, ids, log, meta = saved.restore(a.out, a.storage, name, opt, seed)
    ref = log["records"][-1]
    cold = json.loads(setup.setup_path(a, name).read_text())
    batches = ids[saved.matrix.STEPS :]
    assert len(batches) == 16
    result = {
        "meta": meta,
        "scores": {},
        "source": source(),
        "calibration": exp.signature(ids[:4]),
    }
    orig, routes = route_score(model, batches)

    def add(label, candidate):
        scores, assigned = route_score(candidate, batches)
        if routes is not None:
            scores["expert_overlap"] = (
                (routes.unsqueeze(-1) == assigned.unsqueeze(-2))
                .any(-1)
                .float()
                .mean((0, 2, 3))
                .tolist()
            )
        result["scores"][label] = scores
        print(meta["key"], label, scores["loss"], scores["accuracy"], flush=True)
        return scores

    for mode in ("nv", "mx", "linear_bf16", "bf16"):
        candidate = setup.prepare(session, model, mode)
        if mode in ("nv", "mx") and cold["meta"]["key"] == meta["key"]:
            for row in cold["modes"][mode]["calls"]:
                if (
                    exp.signature(candidate(setup.inputs(ids, row["shape"])))
                    != row["hash"]
                ):
                    raise ValueError("Reload changed outputs")
        scores = add(mode, candidate)
        if mode in ("bf16", "nv"):
            reference = ref["common" if mode == "bf16" else "native"]
            if any(scores[k] != reference[k] for k in reference):
                raise ValueError(
                    ("Unmatched reference", mode, scores["loss"], reference)
                )
        if mode == "nv":
            if not all(scores[k] == v for k, v in orig.items()) or not all(
                s == 1 for s in scores.get("expert_overlap", [])
            ):
                raise ValueError("Snapshot changed logits metrics or expert selection")
            nv = candidate
    xs = collect(nv, ids[:4])
    fitted, seconds = exp.elapsed(lambda: ev.change(model, nv, xs))
    result["extra_fit_s"] = seconds
    add("fit", fitted)
    for draw in (0, *DRAWS):
        for both in (False, True):
            scores = add(f"{draw}_{46 if both else 6}", replace(model, nv, draw, both))
            if not draw and both and scores != result["scores"]["nv"]:
                raise ValueError("Identical policy has changed")
    return result


def run(a):
    before = ev.cache_signature(a.cache)
    if not before:
        raise ValueError("Expected tuned caches")
    for case in saved.cases(a.shard):
        path = a.out / f"quality-{saved.key(*case)}.json"
        if path.exists():
            if json.loads(path.read_text())["source"] != source():
                raise ValueError("Changed source")
            continue
        # Keep the training checkpoint constructor outside inference_mode.
        with rtx.inference(cache_dir=a.cache, policy=exp.POLICY) as session:
            result = check(a, session, *case)
        if ev.cache_signature(a.cache) != before:
            raise ValueError("Unexpected retune")
        result["observations"] = before
        setup.write(path, result)


if __name__ == "__main__":
    with (
        torch.no_grad(),
        torch.cuda.stream(torch.cuda.Stream()),
        patch(
            "rtx.autotune.runtime.run_runtime_config_tuner",
            side_effect=AssertionError("Unexpected retune"),
        ),
    ):
        run(setup.args())
