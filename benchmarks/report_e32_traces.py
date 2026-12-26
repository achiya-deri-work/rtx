"""Per-node CUDA graph profiles for the E32 shared layer and step traces."""

import argparse
import csv
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from statistics import median


def graphs(path, prefix):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    pairs = db.execute(
        "SELECT text,start,end FROM NVTX_EVENTS WHERE text LIKE ? ORDER BY start",
        (prefix + "_%",),
    ).fetchall()
    assert len(pairs) == 2
    for tag, lo, hi in pairs:
        grouped = defaultdict(list)
        for r in db.execute(
            """
        SELECT k.graphId, k.graphNodeId, k.start, k.end, s.value, k.registersPerThread,
               k.gridX*k.gridY*k.gridZ, k.blockX*k.blockY*k.blockZ, k.streamId,k.correlationId
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
        WHERE k.start BETWEEN ? AND ? AND k.graphId IS NOT NULL ORDER BY k.start
        """,
            (lo, hi),
        ):
            assert r[3] <= hi
            grouped[r[0]].append(r[1:])
        for phase, rows in zip(
            ("forward", "backward") if prefix == "shared" else ("update",),
            grouped.values(),
            strict=True,
        ):
            yield tag.split("_", 1)[1], phase, rows
    db.close()


def clean(name):
    return re.sub(
        r"(_object_at|_tensorptr|_tensor_).*", "", name.removeprefix("kernel_cutlass_")
    )


def layer(path, tokens):
    for arm, phase, rows in graphs(path, "shared"):
        nodes = defaultdict(list)
        for node, start, end, k, regs, blocks, threads, stream, _ in rows:
            nodes[node].append((start, end, k, regs, blocks, threads, stream))
        steps = list(zip(*nodes.values(), strict=True))
        assert len(steps) == 24
        starts = [min(r[0] for r in step) for step in steps]
        spans = [
            (max(r[1] for r in step) - t) / 1000
            for step, t in zip(steps, starts, strict=True)
        ]
        for index, seq in enumerate(nodes.values()):
            _, _, k, regs, blocks, threads, stream = seq[0]
            yield {
                "tokens": tokens,
                "arm": arm,
                "phase": phase,
                "node": index,
                "kernel": clean(k),
                "regs": regs,
                "blocks": blocks,
                "threads": threads,
                "stream": stream,
                "start_us": median(
                    (r[0] - t) / 1000 for r, t in zip(seq, starts, strict=True)
                ),
                "duration_us": median((r[1] - r[0]) / 1000 for r in seq),
                "span_us": median(spans),
            }


def updates(path, tokens):
    for arm, _, rows in graphs(path, "decoder"):
        calls = defaultdict(list)
        for n, st, en, k, regs, blocks, threads, stream, corr in rows:
            calls[corr].append((st, en, clean(k)))
        assert len(calls) == 12
        for step, call in enumerate(calls.values(), 13):
            busy = route = columns = quantile = attention = 0
            last = call[0][0]
            for st, en, k in call:
                busy += max(0, en - max(st, last))
                last = max(last, en)
                if "routing_" in k:
                    route += en - st
                    if "FlatColumns" in k:
                        columns += en - st
                    if "QuantileKernel" in k:
                        quantile += en - st
                if "flash_" in k:
                    attention += en - st
            span = last - call[0][0]
            yield {
                "tokens": tokens,
                "arm": arm,
                "step": step,
                "kernel_count": len(call),
                "graph_ms": span / 1e6,
                "gaps_ms": (span - busy) / 1e6,
                "route_ms": route / 1e6,
                "columns_ms": columns / 1e6,
                "quantile_ms": quantile / 1e6,
                "flash_ms": attention / 1e6,
            }


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("traces", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    write(
        a.out / "shared.csv",
        [
            r
            for i in (0, 1)
            for r in layer(a.traces / f"shprof{i}.sqlite", 4096 * (i + 1))
        ],
    )
    write(
        a.out / "decoder.csv",
        [
            r
            for i in (0, 1)
            for r in updates(a.traces / f"steptrace{i}.sqlite", 4096 * (i + 1))
        ],
    )
