"""Audit 8K E32 dY preparation, compiled replays, and CUDA stream overlap."""

import argparse
import json
import math
import sqlite3
from collections import defaultdict
from pathlib import Path
from statistics import median

from .report_situ_compact_banks import layer, write
from .score_nvfp4_goal import quantile


def overlap(path):
    groups = defaultdict(lambda: defaultdict(dict))
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as con:
        for label, replay, name, start, end, stream in con.execute("""
        SELECT n.text,n.start,s.value,k.start,k.end,k.streamId
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON s.id=k.shortName
        JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.correlationId=k.correlationId
        JOIN NVTX_EVENTS n ON r.start BETWEEN n.start AND n.end
        WHERE n.text LIKE 'situ_0_%_b'
        AND (s.value LIKE '%ScatterRow%' OR s.value LIKE '%TokenTile%')
        ORDER BY k.start"""):
            key = "row" if "ScatterRow" in name else "tile"
            assert key not in groups[label][replay]
            groups[label][replay][key] = (start, end, stream)
    rows = []
    for arm in ("prior", "direct", "parallel"):
        samples = groups[f"situ_0_{arm}_b"]
        assert len(samples) == 12
        for i, pair in enumerate(samples.values()):
            a, b = pair["row"], pair["tile"]
            assert (a[2] != b[2]) == (arm == "parallel")
            rows.append(
                {
                    "variant": arm,
                    "replay": i,
                    "row_us": (a[1] - a[0]) / 1000,
                    "tile_us": (b[1] - b[0]) / 1000,
                    "overlap_us": max(0, min(a[1], b[1]) - max(a[0], b[0])) / 1000,
                    "span_us": (max(a[1], b[1]) - min(a[0], b[0])) / 1000,
                }
            )
    return rows


def report(root):
    phases, screen = [], []
    for gpu in (0, 1):
        doc = json.loads((root / f"all{gpu}.json").read_text())
        for variant in (
            ("direct", "tile", "parallel") if gpu == 0 else ("tile", "parallel")
        ):
            data = json.loads((root / f"{variant}0-{gpu}.json").read_text())
            assert doc["shape"] == data["shape"] and doc["board"] == data["board"]
            phases.extend(layer(data, variant, 0, gpu))
        assert len(doc["warm"]) == 55 and doc["warm"].keys() == doc["pressure"].keys()
        for key in doc["warm"]:
            for mode in ("warm", "pressure"):
                times = doc[mode][key]
                assert len(times) == 24 and all(0 < t < math.inf for t in times)
                screen.append(
                    {
                        "gpu": gpu,
                        "schedule": key,
                        "mode": mode,
                        "p50_us": median(times),
                        "p95_us": quantile(times, 0.95),
                        "p99_us": quantile(times, 0.99),
                    }
                )
    write(root / "phases.csv", phases)
    write(root / "screen.csv", screen)
    if (root / "prof0.sqlite").exists():
        write(root / "overlap.csv", overlap(root / "prof0.sqlite"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
