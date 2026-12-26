"""Measure the union of GPU kernel intervals within synchronized AdamW ranges."""

import argparse
import itertools
import json
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


def intervals(events):
    if not events:
        raise ValueError("No kernels in training step")
    events = sorted(events)
    start = events[0][0]
    end = start
    active = 0
    duration = Counter()
    counts = Counter()
    for a, b, name in events:
        if b <= a:
            raise ValueError("Invalid interval")
        active += max(0, b - max(a, end))
        end = max(b, end)
        family = re.sub(
            r"(_object_at|_tensorptr|_tensor_).*",
            "",
            name.removeprefix("kernel_cutlass_"),
        )
        duration[family] += (b - a) / 1e6
        counts[family] += 1
    return (
        {
            "span_ms": (end - start) / 1e6,
            "covered_ms": active / 1e6,
            "gap_ms": (end - start - active) / 1e6,
            "kernels": len(events),
        },
        duration,
        counts,
    )


def report(path):
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    windows = con.execute("""
        SELECT text, start, end FROM NVTX_EVENTS WHERE text LIKE 'training_%'
        ORDER BY start
    """).fetchall()
    if not windows or any(a[2] > b[1] for a, b in itertools.pairwise(windows)):
        raise ValueError("Missing or overlapping training windows")
    labels = defaultdict(list)
    events = con.execute("""
        SELECT k.start, k.end,
               CASE WHEN d.value LIKE '%FillFunctor%' THEN 'FillFunctor'
                    ELSE s.value END
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON s.id=k.shortName
        LEFT JOIN StringIds d ON d.id=k.demangledName ORDER BY k.start
    """).fetchall()
    pos = 0
    for label, a, b in windows:
        first = pos
        while pos < len(events) and events[pos][0] < b:
            if events[pos][0] < a or events[pos][1] > b:
                raise ValueError("Unassigned kernels")
            pos += 1
        labels[label].append(intervals(events[first:pos]))
    if pos != len(events):
        raise ValueError("Trailing kernels")
    table = {}
    for label, rows in labels.items():
        if len(rows) != 5:
            raise ValueError("Expected five updates")
        totals = {k: median(r[0][k] for r in rows) for k in rows[0][0]}
        by_name = {}
        for name in sorted({n for r in rows for n in r[1]}):
            by_name[name] = {
                "ms": median(r[1][name] for r in rows),
                "count": median(r[2][name] for r in rows),
            }
        table[label] = {**totals, "samples": [r[0] for r in rows], "families": by_name}
        print(label, totals, flush=True)
    return table


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.write_text(
        json.dumps(report(args.trace), indent=1, allow_nan=False) + "\n"
    )
