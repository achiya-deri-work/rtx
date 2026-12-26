"""Attribute E32 masked graph time without counting concurrent launches twice."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from .report_e32_traces import clean, graphs, write


def group(name):
    if "rtxkernelsrouting_" in name:
        if "Quota" in name:
            return "quota"
        if "Quantile" in name:
            return "quantile"
        if "Flat" in name or "Sinkhorn" in name:
            return "sinkhorn"
        return "other_router"
    if name.startswith("flash_"):
        return "sdpa"
    if name == "indexing_backward_kernel":
        return "embedding_dw"
    if "Rotary" in name:
        return "rope"
    return "other"


def interval(rows):
    # Credit overlapping time equally to the active kernels. These are wall
    # shares in the traced graph, not expected standalone savings.
    by_time = defaultdict(list)
    for i, (_, start, end, *_) in enumerate(rows):
        by_time[start].append((i, True))
        by_time[end].append((i, False))
    active = set()
    last = min(by_time)
    times = [0.0] * len(rows)
    gap = 0
    for t in sorted(by_time):
        dt = t - last
        if active:
            for i in active:
                times[i] += dt / len(active)
        else:
            gap += dt
        for i, enter in by_time[t]:
            if enter:
                active.add(i)
            else:
                active.remove(i)
        last = t
    assert not active and abs(sum(times) + gap - (last - min(by_time))) < 1e-3
    return times, gap


def reduce_step(rows):
    names = [clean(r[3]) for r in rows]
    assert names.count("indexing_backward_kernel") == 1
    assert names.count("flash_fwd_kernel") == 6
    # Last backward operations are the tied embedding add and gradient merge.
    index = names.index("indexing_backward_kernel")
    assert names[index + 1].startswith("triton_poi_fused_embedding_dense_backward")
    assert names[index + 2 : index + 5] == [
        "Kernel2",
        "vectorized_elementwise_kernel",
        "reduce_kernel",
    ]
    totals = defaultdict(float)
    times, gap = interval(rows)
    kernels = defaultdict(list)
    for i, (r, t) in enumerate(zip(rows, times, strict=True)):
        key = "optimizer_tail" if i >= index + 4 else group(names[i])
        totals[key] += t / 1e6
        kernels[key, names[i]].append((r[2] - r[1]) / 1e3)
    return dict(
        graph_ms=(sum(times) + gap) / 1e6,
        gap_ms=gap / 1e6,
        nodes=len(rows),
        **{k + "_ms": totals[k] for k in sorted(totals)},
    ), kernels


def main(root, out):
    timings = []
    families = []
    for i, opt in enumerate(("adamw", "muon")):
        tags = set()
        for arm, _, rows in graphs(root / f"bidiupdates{i}.sqlite", "masked"):
            tags.add(arm)
            calls = defaultdict(list)
            for row in rows:
                calls[row[-1]].append(row)
            assert len(calls) == 12
            stats = defaultdict(list)
            group_rows = []
            for step, call in enumerate(calls.values(), 13):
                t, f = reduce_step(call)
                group_rows.append(t)
                timings.append(dict(optimizer=opt, arm=arm, step=step, **t))
                for key, values in f.items():
                    stats[key].append((len(values), sum(values)))
            for (category, kernel), values in stats.items():
                assert len(values) == 12
                families.append(
                    {
                        "optimizer": opt,
                        "arm": arm,
                        "category": category,
                        "kernel": kernel,
                        "launches": median(v[0] for v in values),
                        "sum_us": median(v[1] for v in values),
                    }
                )
            print(
                opt,
                arm,
                {k: round(median(r[k] for r in group_rows), 3) for k in group_rows[0]},
            )
        assert tags == {"mx", "publish"}
    write(out / "timings.csv", timings)
    write(out / "kernels.csv", families)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    main(args.root, args.out)
