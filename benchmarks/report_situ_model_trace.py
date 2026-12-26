"""Aggregate graph nodes by short kernel name within each tagged training step."""

import argparse
import csv
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


def summarize(path, split_gemm=False, *, classify=None):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    groups = defaultdict(lambda: defaultdict(list))
    rows = db.execute("""
    SELECT n.text,n.start,s.value,k.start,k.end,demangled.value
    FROM CUPTI_ACTIVITY_KIND_KERNEL k
    JOIN StringIds s ON s.id=k.shortName
    JOIN StringIds demangled ON demangled.id=k.demangledName
    JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.correlationId=k.correlationId
    JOIN NVTX_EVENTS n ON r.start BETWEEN n.start AND n.end AND n.globalTid=r.globalTid
    WHERE n.text LIKE 'situ_E%' ORDER BY k.start
    """)
    for label, step, name, start, end, full in rows:
        if split_gemm and name == "Kernel2":
            name = full
        name = re.sub(
            r"(_object_at|_tensorptr|_tensor_).*",
            "",
            name.removeprefix("kernel_cutlass_"),
        )
        groups[label][step].append((classify(name) if classify else name, start, end))
    total = db.execute("SELECT count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
    db.close()
    tagged = sum(len(sample) for group in groups.values() for sample in group.values())
    if len(groups) != 2 or tagged != total:
        raise ValueError((len(groups), tagged, total))
    for label, group in groups.items():
        assert len(group) == 12
        # The conditional repair loop has a data-dependent trip count.
        names = {k for sample in group.values() for k, _, _ in sample}
        counts = defaultdict(list)
        times = defaultdict(list)
        spans = []
        for sample in group.values():
            observed = Counter(k for k, _, _ in sample)
            spans.append(
                (max(e for _, _, e in sample) - min(s for _, s, _ in sample)) / 1000
            )
            durations = Counter()
            for k, start, end in sample:
                durations[k] += (end - start) / 1000
            for k in names:
                counts[k].append(observed[k])
                times[k].append(durations[k])
        for k in sorted(times, key=lambda k: (-median(times[k]), k)):
            yield {
                "label": label,
                "steps": len(group),
                "span_us": median(spans),
                "name": k,
                "calls_min": min(counts[k]),
                "calls": median(counts[k]),
                "calls_max": max(counts[k]),
                "sum_us": median(times[k]),
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--split-gemm", action="store_true")
    args = p.parse_args()
    rows = [r for path in args.sources for r in summarize(path, args.split_gemm)]
    with args.out.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
