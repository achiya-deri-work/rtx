"""Join E32 Systems graph nodes to Compute counters by launch identity."""

import argparse
import csv
import sqlite3
from collections import defaultdict
from math import prod
from pathlib import Path
from statistics import median

from .report_situ_backward import counters


def signature(name, blocks, threads, regs):
    if "distribution_elementwise_grid_stride_kernel" in name:
        name = "distribution_elementwise_grid_stride_kernel"
    return name.split("_object_at")[0][:80], blocks, threads, regs


def report(trace, raw):
    # Counter run covers published and MX, in that order for each shape.
    indexed = defaultdict(list)
    for name, grid, block, m in counters(raw):
        if "vectorized_elementwise_kernel" in name:
            # Graph RNG setup launches outside the recorded graphs.
            continue
        indexed[signature(name, prod(grid), prod(block), m["reg"])].append(m)

    db = sqlite3.connect(f"file:{trace}?mode=ro", uri=True)
    for tag, lo, hi in db.execute(
        "select text,start,end from NVTX_EVENTS where text like 'e32_%' order by start"
    ):
        _, idx, arm = tag.split("_")
        graphs = {}
        for gid, node, st, en, k, r, g, t in db.execute(
            """
          SELECT k.graphId,k.graphNodeId,k.start,k.end,v.value,k.registersPerThread,
                 k.gridX*k.gridY*k.gridZ,k.blockX*k.blockY*k.blockZ
          FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds v ON k.shortName=v.id
          WHERE k.start BETWEEN ? AND ? AND k.graphId IS NOT NULL ORDER BY k.start""",
            (lo, hi),
        ):
            graphs.setdefault(gid, defaultdict(list))[node].append((st, en, k, r, g, t))
        for phase, nodes in zip("FBU", graphs.values(), strict=True):
            if phase == "U":
                continue
            starts = [
                min(x[0] for x in step) for step in zip(*nodes.values(), strict=True)
            ]
            spans = [
                (max(x[1] for x in step) - start) / 1000
                for step, start in zip(
                    zip(*nodes.values(), strict=True), starts, strict=True
                )
            ]
            assert len(spans) == 24
            for n, v in enumerate(nodes.values()):
                _, _, kernel, regs, blocks, threads = v[0]
                m = {}
                if arm in ("published", "mx"):
                    key = signature(kernel, blocks, threads, regs)
                    if not indexed[key]:
                        raise ValueError(
                            (
                                tag,
                                n,
                                key,
                                [x for x in indexed if x[1:] == key[1:] and indexed[x]],
                            )
                        )
                    m = indexed[key].pop(0)
                yield dict(
                    tokens=8192 if idx == "0" else 4096,
                    arm=arm,
                    phase=phase,
                    node=n,
                    kernel=kernel.replace("kernel_cutlass_kernel_", "").split(
                        "_object_at"
                    )[0][:90],
                    blocks=blocks,
                    threads=threads,
                    registers=regs,
                    span_us=round(median(spans), 3),
                    offset_us=round(
                        median(
                            (a - t) / 1000 for (a, *_), t in zip(v, starts, strict=True)
                        ),
                        3,
                    ),
                    duration_us=round(median((b - a) / 1000 for a, b, *_ in v), 3),
                    **{
                        k: round(x, 3)
                        for k, x in m.items()
                        if k not in ("reg", "ncu_ns")
                    },
                )
    if any(indexed.values()):
        raise ValueError("Unassigned counter results")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    rows = list(report(args.trace, args.raw))
    with args.out.open("x", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
