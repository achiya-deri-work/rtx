"""Measure decoded gate operand errors and the resulting SiTU dDown on trained states."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from . import probe_tail_gate as screen
from . import probe_tail_gate_gain as correction
from .eden_qkv_source import decode
from .report_nvfp4_tail import write

probe = screen.probe
study = probe.study
job = probe.job
tail = job.tail
eden = tail.eden
BLOCKS = (0, 4, 10, 15)


def metrics(a, b):
    a, b = a.float(), b.float()
    den = b.square().sum()
    return torch.stack(
        [
            ((a - b).square().sum() / den).sqrt(),
            (a * b).sum() / den,
            (a.square().sum() / den).sqrt(),
        ]
    )


@torch.no_grad()
def measure(x, gu, down, dy):
    r, ones, factors = eden._peaks(x, gu, down, 0.5, False)
    fx, fg, _, _ = factors.split(1)
    g, u = F.linear(x, gu).chunk(2, 1)
    ref = tail.decoder.situ_glu(g, u)
    grad = dy.T @ ref
    for case in (*screen.CASES, *correction.PLANS):
        if case == "situ_dw":
            continue
        with correction.policy(None, case):
            a = (*eden._prepare(x, [fx, r], "linear_native_row"), fx)
            b = (*eden._prepare(gu, [fg, ones[: gu.size(0)]], "linear_gu_row"), fg)
            pre, q, sc = eden._mm(a, b, 16, "gate_tma_row", r, factors=factors[:2])
        ga, up = tail.unpack_pre(pre)
        z = tail.decoder.situ_glu(ga, up)
        packed = decode(q, sc, factors[2])
        xh = decode(*a).float() * r[:, None]
        wh = decode(*b).view(-1, 2, 512).transpose(0, 1).reshape_as(gu)
        vals = []
        for name, cand, target in (
            ("x", xh, x),
            ("w", wh, gu),
            ("gate", ga, g),
            ("up", up, u),
            ("z", z, ref),
            ("packed", packed, ref),
            ("dd", dy.T @ z, grad),
            ("packed_dd", dy.T @ packed, grad),
        ):
            vals.append((name, metrics(cand, target)))
        for name, v in vals:
            yield case, name, v


def run(states, seed, ids):
    folder = states / str(seed)
    info = json.loads((folder / "manifest.json").read_text())
    ref = probe.s.first.policy.control(study.ROOT, "pre", seed)
    if info["final"] != ref["final"] or job.board() != ref["board"]:
        raise ValueError("Unmatched checkpoint")
    model = study.build("pre", 16, seed)
    params = list(model.parameters())
    for n in probe.s.STEPS:
        data = torch.load(folder / f"{n}.pt", map_location="cpu", weights_only=True)
        if (
            job.digest([*data["state"], data["rng"]])
            != info["checks"][str(n)]["before"]
        ):
            raise ValueError("Incorrect snapshot")
        with torch.no_grad():
            torch._foreach_copy_(
                params, [v.cuda() for v in data["state"][: len(params)]]
            )
        torch.cuda.set_rng_state(data["rng"])
        records = []

        def capture(m, args, out, records=records):
            records.append((args[0].detach().view(-1, 512), m.source, out))

        handles = [model.layers[i].mlp.register_forward_hook(capture) for i in BLOCKS]
        try:
            loss, _ = job.metrics(model, ids[n])
        finally:
            for hook in handles:
                hook.remove()
        grads = torch.autograd.grad(loss, [r[-1] for r in records])
        for i, (x, mlp, _), dy in zip(BLOCKS, records, grads, strict=True):
            outputs = list(
                measure(
                    x,
                    mlp.gate_up_proj.weight,
                    mlp.down_proj.weight,
                    dy.contiguous().view(-1, 512),
                )
            )
            values = torch.stack([v[-1] for v in outputs])
            if not values.isfinite().all():
                raise ValueError("Nonfinite")
            for (case, name, _), (rel, gain, rms) in zip(
                outputs, values.tolist(), strict=True
            ):
                yield {
                    "seed": seed,
                    "step": n,
                    "block": i + 1,
                    "case": case,
                    "operand": name,
                    "error": rel,
                    "gain": gain,
                    "norm_ratio": rms,
                }
        print(seed, n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("states", type=Path)
    p.add_argument("--shard", type=int, choices=(0, 1), required=True)
    a = p.parse_args()
    study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        ids = job.eden_matrix.make_ids(study.CONFIG, job.TOKENS, False)
        rows = [
            r for seed in study.SEEDS[a.shard :: 2] for r in run(a.states, seed, ids)
        ]
    path = screen.DEST / f"operands{a.shard}.csv"
    if path.exists():
        import csv

        with path.open() as old:
            previous = list(csv.DictReader(old))
        control = [
            {k: str(v) for k, v in row.items()}
            for row in rows
            if row["case"] in screen.CASES
        ]
        if control != previous:
            raise ValueError("Baseline metrics changed")
    else:
        write(path, [row for row in rows if row["case"] in screen.CASES])
    write(
        correction.DEST / f"operands{a.shard}.csv",
        [row for row in rows if row["case"] in correction.PLANS],
    )
