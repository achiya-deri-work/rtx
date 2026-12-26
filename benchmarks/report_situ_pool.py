"""Audit the H128 expert pool transfer screen and summarize paired observations."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from .report_nvfp4_tail import write
from .score_nvfp4_goal import quantile
from .screen_situ_pool import KEYS

ROOT = Path("docs/nvfp4_goal/directional/writeback/transfer/overlap")
SHAPES = ((64, 512, 8, 1024, 128), (128, 256, 4, 768, 128))


def audit(data, device):
    e, c, r, d, h = SHAPES[device]
    assert data["shape"] == [e, c, r, d, h] and data["torch"] == "2.15.0+cu132"
    assert all(set(data[name]) == set(KEYS) for name in ("checks", "ms", "setup"))
    control = data["ms"]["current"]
    for key in KEYS:
        assert data["setup"][key] > 0
        checks = data["checks"][key]
        assert len(checks) == 5 and all(
            0.85 < a <= 1.0001 and 0 <= b < 0.6 for a, b in checks
        )
        assert checks[0] == data["checks"]["current"][0]
        if data.get("setup_seed") == 708:
            assert checks == data["checks"]["current"]
        timings = data["ms"][key]
        assert len(timings) == 12
        for row in timings:
            assert len(row) == 4 and all(0 < v < math.inf for v in row)
            assert abs(sum(row[:3]) - row[3]) < 1e-5
        for i, phase in enumerate(("forward", "backward", "adamw", "total")):
            values = [1000 * t[i] for t in timings]
            baseline = [1000 * t[i] for t in control]
            ratios = [a / b for a, b in zip(baseline, values, strict=True)]
            yield {
                "gpu": device,
                "experts": e,
                "tokens": e * c // r,
                "variant": key,
                "phase": phase,
                "observations": len(values),
                "paired": median(ratios),
                "pooled": median(baseline) / median(values),
                "wins": sum(r > 1 for r in ratios),
                "p50_us": median(values),
                "p95_us": quantile(values, 0.95),
                "p99_us": quantile(values, 0.99),
            }


def report(root):
    docs = [json.loads((root / f"screen{i}.json").read_text()) for i in range(2)]
    assert docs[0]["uuid"] != docs[1]["uuid"]
    write(
        root / "results.csv", [r for i, data in enumerate(docs) for r in audit(data, i)]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=ROOT)
    report(parser.parse_args().root)
