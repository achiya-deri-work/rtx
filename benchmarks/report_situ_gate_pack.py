"""Summarize the first replay graph (forward) per synchronized training range."""

import argparse
import json
import sqlite3
from collections import defaultdict
from pathlib import Path
from statistics import median


def report(path):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    profiles = {}
    for name, lo, hi in db.execute(
        "SELECT text,start,end FROM NVTX_EVENTS WHERE text LIKE 'gate_pack_%'"
    ):
        rows = list(
            db.execute(
                """
            SELECT k.graphId,k.graphNodeId,k.start,k.end,v.value,k.registersPerThread,
                k.gridX*k.gridY*k.gridZ,k.blockX*k.blockY*k.blockZ
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds v ON k.shortName=v.id
            WHERE k.start BETWEEN ? AND ? AND k.graphId IS NOT NULL ORDER BY k.start
            """,
                (lo, hi),
            )
        )
        graphs = list(dict.fromkeys(r[0] for r in rows))
        assert len(graphs) == 2
        nodes = defaultdict(list)
        for gid, node, start, end, kernel, regs, blocks, threads in rows:
            if gid == graphs[0]:
                nodes[node].append((start, end, kernel, regs, blocks, threads))
        assert all(len(v) == 24 for v in nodes.values())
        starts = [min(r[0] for r in step) for step in zip(*nodes.values(), strict=True)]
        spans = [
            (max(r[1] for r in step) - st) / 1000
            for step, st in zip(zip(*nodes.values(), strict=True), starts, strict=True)
        ]
        events = []
        for samples in nodes.values():
            _, _, kernel, regs, blocks, threads = samples[0]
            events.append(
                {
                    "kernel": kernel.split("_object_at")[0][:145],
                    "registers": regs,
                    "blocks": blocks,
                    "threads": threads,
                    "offset_us": [
                        (r[0] - st) / 1000
                        for r, st in zip(samples, starts, strict=True)
                    ],
                    "duration_us": [(r[1] - r[0]) / 1000 for r in samples],
                }
            )
        profiles[name] = {
            "median_us": median(spans),
            "spans_us": spans,
            "nodes": events,
        }
    assert len(profiles) == 6
    return profiles


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.write_text(json.dumps(report(a.trace), indent=2) + "\n")
