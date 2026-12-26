"""Compare compiled gate/up packing and gain against full MXFP8 and NVFP4."""

import argparse
import importlib.util
import json
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from statistics import quantiles
from unittest.mock import patch

import torch

from rtx.experimental_mxfp8_glu import saved_situ

from . import train_tail_gate as train
from .compare_fused_situ_eden import capture, measure
from .compare_situ_backward import ORDERS

job = train.job
DEST = train.gain.screen.DEST / "timing"
peaks = train.gain.eden._peaks


def compiled_peaks(x, gu, down, alpha, compiled, *args):
    # Reproduce the compiled div.full instruction in the eager oracle.
    return peaks(x, gu, down, alpha, True, *args)


def trial(helper, pair, arms):
    data = measure(arms, pair, 12)
    data["arms"] = pair
    for idx, key in enumerate(("forward", "backward", "joint"), 1):
        groups = []
        for order, g in zip(ORDERS, data["groups"], strict=True):
            if [row[0] for row in g] != [pair[int(c == "B")] for c in order]:
                raise ValueError("Order mismatch")
            groups.append(
                {
                    "order": order,
                    **{
                        c: [row[idx] for row in g if row[0] == name]
                        for c, name in zip("AB", pair, strict=True)
                    },
                }
            )
        data[key] = helper.summarize(groups)
        data[key]["percentiles_ms"] = {}
        for c in "AB":
            values = [t for g in groups for t in g[c]]
            q = quantiles(values, n=100, method="inclusive")
            data[key]["percentiles_ms"][c] = [q[i] for i in (49, 94, 98)]
    return data


def run(helper, reverse, case):
    model = train.study.build("pre", 1, 713)
    mlp = model.layers[0].mlp
    x = torch.randn(4096, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x) * 0.001
    args = (x, mlp.source.gate_up_proj.weight, mlp.source.down_proj.weight)
    plan = mlp.schedule

    def nv(*inputs):
        return train.gain.eden.situ_eden(*inputs, schedule=plan, rotation_size=16)

    captures = {}
    stats = {}
    labels = ("mx", "nv", case)
    for k in labels[::-1] if reverse else labels:
        fn = saved_situ if k == "mx" else nv
        start = time.monotonic()
        with train.gain.policy(None, k) if k == case else nullcontext():
            captures[k] = capture(fn, args, dy)
        torch.cuda.synchronize()
        stats[k] = {"setup": time.monotonic() - start, "checks": []}
    for i in range(3):
        with torch.no_grad():
            x.normal_()
            dy.normal_(std=0.001)
        for k, (f, b, y, grads) in captures.items():
            fn = saved_situ if k == "mx" else nv
            with (
                train.gain.policy(None, k) if k == case else nullcontext(),
                patch.object(train.gain.eden, "_peaks", compiled_peaks),
            ):
                expected = fn(*args)
                ref = torch.autograd.grad(expected, args, dy)
            rng = torch.cuda.get_rng_state()
            f.replay()
            b.replay()
            old = [v.clone() for v in (y, *grads)]
            if not y.equal(expected) or not all(torch.isfinite(v).all() for v in old):
                raise ValueError(
                    (
                        "Forward or finite check",
                        k,
                        (y != expected).sum().item(),
                        float(
                            (y.float() - expected.detach().float()).norm()
                            / expected.detach().float().norm()
                        ),
                        [v.isfinite().all().item() for v in old],
                    )
                )
            f.replay()
            b.replay()
            if k != "mx" and grads[0].equal(old[1]):
                raise ValueError("Frozen draws")
            torch.cuda.set_rng_state(rng)
            f.replay()
            b.replay()
            if not all(t.equal(v) for t, v in zip(old, (y, *grads), strict=True)):
                raise ValueError("Replay mismatch")
            err = [
                float((v.float() - a.float()).norm() / a.float().norm())
                for v, a in zip(grads, ref, strict=True)
            ]
            if max(err) > 0.65:
                raise ValueError(("Unexpected gradient error vs fresh draws", err))
            stats[k]["checks"].append(
                {"output": job.digest([y]), "fresh_draw_relative_error": err}
            )
        if captures["nv"][2].equal(captures[case][2]):
            raise ValueError("Inactive change")
    for f, b, _, _ in captures.values():
        for _ in range(20):
            f.replay()
            b.replay()
    torch.cuda.synchronize()
    pairs = [("mx", case), ("nv", case), ("mx", "nv")]
    result = {
        "board": job.board(),
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "shape": [4096, 512, 1280],
        "case": case,
        "source": train.source(),
        "cmd": sys.argv,
        "schedule": asdict(plan),
        "checks": stats,
        "orders": ORDERS,
        "gap": 4,
        "pairs": [],
    }
    for pair in reversed(pairs) if reverse else pairs:
        record = trial(helper, pair, captures)
        result["pairs"].append(record)
        print(
            pair,
            [
                round(record[k]["speedup_a_over_b"], 3)
                for k in ("forward", "backward", "joint")
            ],
            flush=True,
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gpu", type=int, choices=(0, 1))
    p.add_argument("--case", choices=train.CASES, default="full12")
    p.add_argument(
        "--helper",
        type=Path,
        default=Path.home() / ".codex/skills/gpu-benchmarking/scripts/paired_bench.py",
    )
    a = p.parse_args()
    spec = importlib.util.spec_from_file_location("paired_bench", a.helper)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    DEST.mkdir(parents=True, exist_ok=True)
    out = DEST / f"{a.case}-{a.gpu}.json"
    if out.exists():
        raise FileExistsError(out)
    with torch.cuda.stream(torch.cuda.Stream()):
        r = run(helper, bool(a.gpu), a.case)
    with out.open("x") as file:
        file.write(json.dumps(r, indent=1, allow_nan=False) + "\n")
