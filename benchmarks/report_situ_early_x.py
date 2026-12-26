"""Validate full-layer screens, group ratios and overlap for the E32 X study."""

import argparse
import json
import math
import sqlite3
from collections import defaultdict
from pathlib import Path
from statistics import median

from .report_situ_compact_banks import layer, write
from .score_nvfp4_goal import quantile


def trace(path):
    groups = defaultdict(list)
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as c:
        for sample, name, start, end, stream in c.execute("""
        SELECT n.start,s.value,k.start,k.end,k.streamId
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON s.id=k.shortName
        JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.correlationId=k.correlationId
        JOIN NVTX_EVENTS n ON r.start BETWEEN n.start AND n.end
        WHERE n.text='situ_0_early_b' ORDER BY k.start
        """):
            groups[sample].append((name, start, end, stream))
    assert len(groups) == 12
    out = []
    for i, rows in enumerate(groups.values()):

        def one(pattern, rows=rows):
            (row,) = [r for r in rows if pattern in r[0]]
            return row

        h, x, d, late = map(
            one, ("adjointHidden", "run_Early", "CorrectedDerivative", "run_Late")
        )
        assert h[3] == d[3] == late[3] != x[3]
        assert h[2] <= d[1] and max(d[2], x[2]) <= late[1]

        def duration(a):
            return (a[2] - a[1]) / 1e3

        def intersection(a, b):
            return max(0, min(a[2], b[2]) - max(a[1], b[1])) / 1e3

        out.append(
            {
                "replay": i,
                "hidden_us": duration(h),
                "transpose_us": duration(x),
                "derivative_us": duration(d),
                "overlap_hidden_us": intersection(h, x),
                "overlap_derivative_us": intersection(d, x),
                "round_us": duration(late),
                "span_us": (late[2] - min(h[1], x[1])) / 1e3,
            }
        )
    return out


def report(root):
    phases = []
    summary = []
    for gpu in (0, 1):
        data = json.loads((root / f"early0-{gpu}.json").read_text())
        phases.extend(layer(data, "early", 0, gpu))
        for kind, count in (("screen", 15), ("math", 19), ("prefix", 24)):
            doc = json.loads((root / f"{kind}{gpu}.json").read_text())
            assert (
                doc["board"] == data["board"]
                and doc["shape"] == data["shape"]
                and doc["exact"] is True
            )
            times = doc["times_us"]
            assert len(times) == count + 1
            for k, t in times.items():
                assert len(t) == 14 and all(0 < v < math.inf for v in t)
                summary.append(
                    {
                        "gpu": gpu,
                        "screen": kind,
                        "variant": k,
                        "p50_us": median(t),
                        "p95_us": quantile(t, 0.95),
                        "p99_us": quantile(t, 0.99),
                        "speed": median(times["prior"]) / median(t),
                    }
                )
    write(root / "phases.csv", phases)
    write(root / "screens.csv", summary)
    if (root / "prof1.sqlite").exists():
        write(root / "overlap.csv", trace(root / "prof1.sqlite"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
