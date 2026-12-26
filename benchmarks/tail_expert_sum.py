"""Isolate routed NVFP4 errors at fixed learned inputs, assignments and weights."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch

from . import save_eden_transfer as saved
from .eden_sparse import situ_eden_routed_experts, situ_glu
from .tail_grid import ROOT


def source():
    return sha256(Path(__file__).read_bytes() + saved.source().encode()).hexdigest()


def isolate(mlp, z, route):
    ids, weights, inv = route
    n, k = inv.shape
    if not ids.flatten()[inv].equal(
        torch.arange(n, device=z.device)[:, None].expand(-1, k)
    ):
        raise ValueError("Non-invertible route")
    w = weights.flatten()[inv].float()
    if k != 4 or w.min() <= 0 or (w.sum(1) - 1).abs().max() > 1e-6:
        raise ValueError("Expected four positive normalized weights")

    def run(values):
        return situ_eden_routed_experts(
            z,
            mlp.gate_up,
            mlp.down,
            (ids, values, inv),
            schedule=mlp.plan,
            route_gradient="hidden",
            rotation_size=16,
            square_weights=mlp.square,
            fixed_weight_scale=mlp.fixed_weight_scale,
        ).float()

    actual = run(weights)
    pieces = []
    for i in range(k):
        one = torch.zeros_like(weights)
        one.flatten()[inv[:, i]] = 1
        pieces.append(run(one))
    nv = torch.stack(pieces, 1)
    g, u = (z[ids].float() @ mlp.gate_up.float().mT).chunk(2, -1)
    ref = (situ_glu(g, u) @ mlp.down.float().mT).flatten(0, 1)[inv]

    def power(x):
        return x.square().mean()

    mismatch = (power((nv * w[..., None]).sum(1) - actual) / power(actual)).sqrt()
    if not mismatch < 1e-5:
        raise ValueError(("Route reconstruction failed", mismatch.item()))
    order = w.argsort(1, descending=True)
    idx = order[..., None].expand_as(ref)
    y = ref.gather(1, idx)
    error = (nv - ref).gather(1, idx)
    weights = w.gather(1, order)
    result = []
    for count in range(1, k + 1):
        c = weights[:, :count, None]
        c = c / c.sum(1, keepdim=True)
        s = y[:, :count]
        e = error[:, :count]
        signal = (s * c).sum(1)
        noise = (e * c).sum(1)
        result.append(
            torch.stack(
                [
                    power(noise),
                    power(signal),
                    noise.var(correction=0),
                    signal.var(correction=0),
                    (e * c).square().sum(1).mean(),
                    (s * c).square().sum(1).mean(),
                    power(e.sum(1)),
                    power(s.sum(1)),
                    c.square().sum(1).mean(),
                    noise.mean(),
                    signal.mean(),
                    mismatch,
                ]
            )
        )
    return torch.stack(result)


FIELDS = ["mse", "signal", "noise_var", "signal_var", "independent", "signal_diag", "raw_mse", "raw_signal", "weight_energy", "error_mean", "signal_mean", "reconstruction"]


@torch.no_grad()
def measure(storage, name, opt, seed):
    model, ids, log, meta = saved.restore(saved.OUT, storage, name, opt, seed)
    batches = ids[saved.matrix.STEPS :]
    if len(batches) != 16 or not all(m.mlp.mode == "fixed" for m in model.layers):
        raise ValueError("Unexpected architecture or holdout")
    routes = []
    handles = [
        b.mlp.router.register_forward_hook(
            lambda mod, args, out: routes.append((args[0], out))
        )
        for b in model.layers
    ]
    rows = []
    try:
        for j, t in enumerate(batches):
            routes.clear()
            model(t[:, :-1].contiguous())
            if len(routes) != len(handles):
                raise ValueError("Missing route")
            values = torch.stack(
                [isolate(b.mlp, *p) for b, p in zip(model.layers, routes, strict=True)]
            )
            for layer, v in enumerate(values.tolist(), 1):
                for k, metrics in enumerate(v, 1):
                    rows.append(
                        {
                            "layer": layer,
                            "batch": j,
                            "k": k,
                            **dict(zip(FIELDS, metrics, strict=True)),
                        }
                    )
            if j % 4 == 0:
                print(opt, seed, j, rows[-1], flush=True)
    finally:
        for h in handles:
            h.remove()
    return {
        "source": source(),
        "opt": opt,
        "seed": seed,
        "checkpoint": meta,
        "validation": log["validation_hash"],
        "rows": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("storage", type=Path)
    p.add_argument("--shard", type=int, choices=(0, 1), required=True)
    p.add_argument("--out", type=Path, default=ROOT / "experts")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.cuda.stream(torch.cuda.Stream()):
        for name, opt, seed in saved.cases(a.shard):
            if name != "moe82":
                continue
            dest = a.out / f"{opt}-{seed}.json"
            if dest.exists():
                if json.loads(dest.read_text())["source"] != source():
                    raise ValueError("Changed source")
                continue
            r = measure(a.storage, name, opt, seed)
            with dest.open("x") as f:
                json.dump(r, f, indent=2, allow_nan=False)
