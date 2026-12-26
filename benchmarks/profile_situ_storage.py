"""Measure live and peak PyTorch allocations over one complete SiTU layer."""

import argparse
import json
from pathlib import Path

import torch

from .compare_situ_mx import candidate, cases, inputs


def sample(fn, args, dy):
    torch.cuda.synchronize()
    start = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(627)
    y = fn(*args)
    torch.cuda.synchronize()
    live = torch.cuda.memory_allocated() - start
    fpeak = torch.cuda.max_memory_allocated() - start
    torch.cuda.reset_peak_memory_stats()
    g = torch.autograd.grad(y, args, dy)
    torch.cuda.synchronize()
    bpeak = torch.cuda.max_memory_allocated() - start
    return {
        "saved_output_and_live_bytes": live,
        "forward_peak_bytes": fpeak,
        "backward_peak_bytes": bpeak,
    }, (y.detach(), *g)


def compare(report, index, panel):
    shape, base = cases("moe")[index]
    args, ids, inv, dy = inputs(shape)
    row = next(r for r in report["rows"] if tuple(r["shape"]) == shape)
    result = {"shape": shape, "down_panel": panel, "variants": {}}
    observed = []
    for arm, width in (("mx", 0), ("nv", 0), ("nv", panel)):
        plan = {**base, "scatter_input": True, "down_panel": width}
        fn, _ = candidate("moe", arm, plan, row["selected"][arm], ids, inv)
        compiled = torch.compile(
            fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
        for _ in range(3):
            torch.autograd.grad(compiled(*args), args, dy)
        data, out = sample(compiled, args, dy)
        result["variants"][arm + str(width)] = data
        if arm == "nv":
            observed.append(out)
    for left, right in zip(*observed, strict=True):
        assert torch.equal(left, right)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    rows = []
    report = json.loads(Path("docs/nvfp4_goal/moe.json").read_text())
    for idx, width in ((2, 256), (4, 256), (7, 128), (5, 256)):
        torch.compiler.reset()
        rows.append(compare(report, idx, width))
        print(rows[-1], flush=True)
        a.output.write_text(json.dumps(rows, indent=2) + "\n")
