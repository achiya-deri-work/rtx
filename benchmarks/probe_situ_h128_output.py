"""Check forward schedules for both E128 projection formats."""

import argparse
import json
from pathlib import Path

import torch

from . import compare_situ_mx as pair
from .report_situ_h128_batch import load
from .tune_situ_h128_front import directions, inputs, operator, settings


def screen(record, role="out"):
    e, _, _, d, _ = record["bank"]
    m = record["tokens"]
    device = str(torch.cuda.get_device_properties(0).uuid)
    if m == 65536:
        from .report_situ_h128_scale import CONTROL, ROOT, hashes, verify

        ref = load(CONTROL)
        verify("long", record, ref, ref["device"], hashes(m))
        assert device == load(ROOT / "hdxorder64.json")["device"]
    else:
        assert device == record["device"]
    assert str(torch.__version__) == record["torch"]
    args, dy = inputs(m, d, role, 8113)
    x, w = args
    y = x.float() @ w.float().T
    ref = (y.detach(), *torch.autograd.grad(y, args, dy))
    plans = record["selected"].copy()
    results = {}
    for mode in ("mx", "nv"):
        p = plans[role + mode]
        configs = (
            [dict(p, f=f) for f in ("n2", "m2", "n4", "n1")]
            if mode == "mx"
            else [
                [f, *p[1:]] for f in ("k256", "plain", "k256_full_n", "projection_wide")
            ]
        )
        if m == 65536 and mode == "nv":
            configs = [p, *[c for c in configs if c != p], ["k256_split", *p[1:]]]
        assert configs[0] == p
        results[mode] = []
        original = None
        for cfg in configs:
            torch.compiler.reset()
            torch.manual_seed(321)
            graph = pair.capture(operator(mode, role, cfg, args), args, dy)
            torch.manual_seed(321)
            ms, errors = pair.screen(graph, ref)
            if original is None:
                original = graph[2:]
            exact = all(
                torch.equal(a, b)
                for a, b in zip(
                    (original[0], *original[1]), (graph[2], *graph[3]), strict=True
                )
            )
            results[mode].append(
                {"config": cfg, "ms": ms, "errors": errors, "exact": exact}
            )
            print(mode, cfg, ms, exact, flush=True)
        best = min((r for r in results[mode] if r["exact"]), key=lambda r: r["ms"][0])
        if best["ms"][0] <= results[mode][0]["ms"][0] * 0.985:
            plans[role + mode] = best["config"]
    return {
        "device": device,
        "bank": record["bank"],
        "tokens": m,
        "torch": record["torch"],
        "screen": results,
        "selected": plans,
        role: directions(e, m, d, role, plans),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--role", choices=("qkv", "out"), default="out")
    a = parser.parse_args()
    if a.out.exists():
        parser.error("Use a fresh output")
    settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        run = screen(load(a.source), a.role)
    with a.out.open("x") as f:
        json.dump(run, f, allow_nan=False)
        f.write("\n")
