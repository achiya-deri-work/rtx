"""Break down paired E32 trace captures, splitting overlap equally."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .report_e32_traces import clean, graphs, write
from .report_masked_profile import interval


def bucket(name):
    if "rtxkernelsrouting_" in name:
        return "routing"
    if name.startswith("flash_"):
        return "flash"
    if name.startswith("kernel_Rotary"):
        return "rotary"
    if name.startswith("triton_"):
        return "inductor"
    if (
        name.startswith("kernel_rtxkernelspingpongPingPongGemm")
        or "MXFP8GemmKernel" in name
    ):
        return "gemm"
    if name.startswith(("Kernel2", "splitKreduce_kernel")):
        return "torch_mm"
    return "other"


def records(folder):
    for i, opt in enumerate(("adamw", "muon")):
        path = folder / f"tracebanks{i}.sqlite"
        checks = json.loads(path.with_suffix(".json").read_bytes())
        for arm, _, rows in graphs(path, "expert"):
            assert len(checks["history"][arm]) == 24
            calls = defaultdict(list)
            for r in rows:
                calls[r[-1]].append(r)
            assert len(calls) == 12
            for j, call in enumerate(calls.values(), 13):
                names = [clean(r[3]) for r in call]
                assert names.count("flash_fwd_kernel") == 6
                (start,) = [
                    i
                    for i, n in enumerate(names)
                    if n.startswith("kernel_Orderedwidth")
                ]
                assert names[start + 1 : start + 4] == [
                    "Kernel2",
                    "vectorized_elementwise_kernel",
                    "reduce_kernel",
                ]
                costs, gap = interval(call)
                totals = defaultdict(float)
                for t, n in zip(costs[: start + 3], names[: start + 3], strict=True):
                    totals[bucket(n)] += t / 1000
                yield dict(
                    optimizer=opt,
                    arm=arm,
                    step=j,
                    nodes=len(names),
                    span=(sum(costs) + gap) / 1000,
                    gap=gap / 1000,
                    optimizer_busy=sum(costs[start + 3 :]) / 1000,
                    **dict(sorted(totals.items())),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    write(args.out, list(records(args.folder)))
