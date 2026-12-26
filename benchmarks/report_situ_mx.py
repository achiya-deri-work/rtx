"""Summarize NVTX-tagged SiTU phases from an Nsight Systems SQLite export."""

import json
import re
import sqlite3
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import median


def report(path):
    c = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    rows = defaultdict(lambda: defaultdict(list))
    for label, id_, kernel, start, end in c.execute("""
    SELECT n.text,n.start,s.value,k.start,k.end
    FROM CUPTI_ACTIVITY_KIND_KERNEL k
    JOIN StringIds s ON s.id=k.shortName
    JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.correlationId=k.correlationId
    JOIN NVTX_EVENTS n ON r.start BETWEEN n.start AND n.end
    WHERE n.text LIKE 'situ_%' ORDER BY k.start
    """):
        name = re.sub(
            r"(_object_at|_tensorptr|_tensor_).*",
            "",
            kernel.removeprefix("kernel_cutlass_"),
        )
        rows[label][id_].append((name, start, end))
    total = c.execute("SELECT count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
    count = sum(len(nodes) for samples in rows.values() for nodes in samples.values())
    if not rows or count != total:
        raise ValueError((count, total))
    result = {}
    for label, samples in rows.items():
        assert len(samples) == 12
        details = []
        for instances in zip(*samples.values(), strict=True):
            names = {x[0] for x in instances}
            assert len(names) == 1, names
            details.append(
                (names.pop(), median([b - a for _, a, b in instances]) / 1000)
            )
        span = (
            median(
                max(b for _, _, b in sample) - min(a for _, a, _ in sample)
                for sample in samples.values()
            )
            / 1000
        )
        result[label] = {
            "samples": len(samples),
            "span_us": span,
            "kernels_us": details,
        }
    return result


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(report(a.trace), indent=1) + "\n")
