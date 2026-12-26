"""Audit E32 training comparisons and recompute all paired group ratios."""

import argparse
import json
import math
import sqlite3
from pathlib import Path
from statistics import median

from . import compare_situ_compact_banks as trial
from .report_nvfp4_tail import write
from .score_nvfp4_goal import quantile

ROOT = Path("docs/nvfp4_goal/compact_banks")
CONTROL = ROOT.parent / "tail/precision/batch/speed/thorough/update/native"


def layer(doc, variant, idx, gpu):
    ref = json.loads((CONTROL / f"bank{idx}-{gpu}.json").read_text())
    assert all(
        ref[k] == doc[k]
        for k in ("nv", "mx", "board", "torch", "shape", "idx", "reverse")
    )
    assert doc["exact"] is True and doc["idx"] == idx and doc["reverse"] is bool(gpu)
    assert doc.get("variant", "compact") == variant
    assert doc["plan"] == (
        list(trial.PLANS[idx]) if variant == "compact" or idx == 5 else None
    )
    assert doc["counts"] == {"prior": ref["counts"], "nv": ref["counts"], "mx": {}}
    assert len(doc["telemetry"]) == 3
    for role in ("prior", "mx", "nv"):
        stats = doc["checks"][role][1]
        assert len(stats) == 5 and all(
            0.85 < c <= 1.00001 and 0 <= err < 0.6 for c, err in stats
        )
    assert doc["checks"]["prior"][1] == doc["checks"]["nv"][1]
    rows = []
    for base in ("prior", "mx"):
        records = doc["results"][base]
        groups = records["groups"]
        assert records["replays_per_sample"] == 24
        labels = (base, "nv")[:: -1 if gpu else 1]
        for group, order in zip(groups, trial.pair.ORDERS, strict=True):
            assert [t[0] for t in group] == [labels[int(x == "B")] for x in order]
            for _, f, b, joint in group:
                assert (
                    0 < f < joint < math.inf
                    and 0 < b < joint
                    and abs(f + b - joint) < 2e-6
                )
        ratios, speed = trial.pair.speed(
            [[("mx" if name == base else "nv", *t) for name, *t in g] for g in groups]
        )
        assert ratios == records["ratios"] and speed == records["speed"]
        for i, phase in enumerate(("fwd", "bwd", "joint")):
            row = {
                "variant": variant,
                "gpu": gpu,
                "tokens": doc["shape"][1] * 8,
                "base": base,
                "phase": phase,
                "speed": speed[i],
                "minimum": min(g[i] for g in ratios),
                "wins": sum(g[i] > 1 for g in ratios),
                "above_135": sum(g[i] >= 1.35 for g in ratios),
            }
            for label, role in (("reference", base), ("candidate", "nv")):
                values = [t[1 + i] for g in groups for t in g if t[0] == role]
                assert len(values) == 16 and median(values) == records["ms"][role][i]
                for p in (50, 95, 99):
                    row[f"{label}_p{p}_us"] = 1000 * quantile(values, p / 100)
            rows.append(row)
    return rows


def overlap(path, idx):
    """Intersect the last two GEMM intervals, keeping each replay separate."""
    query = """SELECT n.text,n.start,k.start,k.end,k.streamId
             FROM CUPTI_ACTIVITY_KIND_KERNEL k
             JOIN StringIds s ON s.id=k.shortName
             JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.correlationId=k.correlationId
             JOIN NVTX_EVENTS n ON r.start BETWEEN n.start AND n.end
             WHERE n.text LIKE 'situ_%' AND s.value LIKE '%PingPongGemm%'
             ORDER BY k.start"""
    result = {}
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as con:
        for name, s, start, end, stream in con.execute(query):
            if name.endswith("_b"):
                result.setdefault(name, {}).setdefault(s, []).append(
                    (start, end, stream)
                )
    rows = []
    for arm in ("prior", "compact", "dx", "dw"):
        samples = result[f"situ_{idx}_{arm}_b"]
        assert len(samples) == 12
        for replay, gemms in enumerate(samples.values()):
            assert len(gemms) == 3
            (_, a, b) = gemms
            assert (a[2] != b[2]) == (arm in ("dx", "dw"))
            rows.append(
                {
                    "idx": idx,
                    "variant": arm,
                    "replay": replay,
                    "first_us": (a[1] - a[0]) / 1000,
                    "second_us": (b[1] - b[0]) / 1000,
                    "overlap_us": max(0, min(a[1], b[1]) - max(a[0], b[0])) / 1000,
                }
            )
    return rows


def report(folder, traces=None):
    rows = []
    screen = []
    for gpu in (0, 1):
        doc = json.loads((folder / f"screen{gpu}.json").read_text())
        ref = json.loads((folder / f"layer{5 * gpu}-{gpu}.json").read_text())
        assert doc["shape"] == ref["shape"] and doc["board"] == ref["board"]
        assert doc["byte_checks"] == 5 and doc["outputs"] == 14
        assert len(doc["timings"]) == 11
        for name, samples in doc["timings"].items():
            assert len(samples) == 14 and all(0 < v < math.inf for v in samples)
            screen.append(
                {
                    "gpu": gpu,
                    "tokens": doc["shape"][1] * 8,
                    "plan": name,
                    "median_us": median(samples[4:]),
                }
            )
        for idx in (0, 5):
            for variant, prefix in (("compact", "layer"), ("dx", "dx"), ("dw", "dw")):
                data = json.loads((folder / f"{prefix}{idx}-{gpu}.json").read_text())
                rows.extend(layer(data, variant, idx, gpu))
        registered = json.loads((folder / f"registered5-{gpu}.json").read_text())
        rows.extend(layer(registered, "registered", 5, gpu))
    if traces:
        intervals = [
            row
            for gpu in (0, 1)
            for row in overlap(traces / f"prof{gpu}.sqlite", gpu * 5)
        ]
        write(folder / "overlap.csv", intervals)
    write(folder / "phases.csv", rows)
    write(folder / "screen.csv", screen)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--traces", type=Path)
    a = p.parse_args()
    report(a.out, a.traces)
