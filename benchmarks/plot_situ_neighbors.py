"""Offline paired validation curves from the audited training records."""

import argparse
import csv
import json
from pathlib import Path

from .report_situ_neighbors import ROOT, report

DEFAULTS = {
    "title": "Projection scales and held-out quality",
    "headline": "Do neighboring scales improve training?",
    "description": "Compare attention projections trained with ordinary NVFP4 4/6 scales and two extra neighbors per scale. Both NVFP4 models keep the same routed and shared SiTU recipe. MXFP8 is the reference throughout.",
    "effect": "Neighbors minus 4/6",
    "candidate": "NVFP4 neighbors",
    "control": "NVFP4 4/6",
    "first": "nv",
    "second": "neighbors",
}


def render(root, labels):
    assert set(labels) == set(DEFAULTS)
    points = []
    with (root / "points.csv").open() as src:
        for row in csv.DictReader(src):
            points.append(
                {
                    key: value if key in ("recipe", "basis", "opt") else float(value)
                    for key, value in row.items()
                }
            )
    assert len(points) == 2 * 3 * 2 * (30 + 5)
    template = Path(__file__).with_suffix(".html").read_text()
    assert {row["recipe"] for row in points} == {labels["first"], labels["second"]}
    for key, value in labels.items():
        tag = f"__{key.upper()}__"
        assert tag in template
        template = template.replace(tag, value)
    data = json.dumps(points, allow_nan=False, separators=(",", ":"))
    (root / "index.html").write_text(template.replace("__POINTS__", data))


def snapshot(root):
    report(root, partial=False)
    render(root, DEFAULTS)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT)
    snapshot(p.parse_args().out)
