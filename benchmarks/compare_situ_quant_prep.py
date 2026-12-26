"""Validate persisted preparation searches in a fresh process, then time compiled pairs."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from rtx.experimental_situ_moe import SiTUExpertSchedule

from . import compare_situ_pair_peak as study
from .tune_situ_quant_prep import tune


def compare(root, indices, reverse, full):
    report = json.loads((root / "search.json").read_text())
    device = str(torch.cuda.get_device_properties(0).uuid)
    assert device == report["device"] and str(torch.__version__) == report["torch"]
    doc = {
        "device": device,
        "torch": report["torch"],
        "reverse": reverse,
        "weight_preparation": "fresh_square_in_forward",
        "optimizer_included": False,
        "rows": [],
    }
    for idx in indices:
        row = next(r for r in report["rows"] if r["index"] == idx)
        actual = tune(idx, root, True, full=full)
        assert actual["selected"] == row["selected"] and actual["base"] == row["base"]
        winner = SiTUExpertSchedule(**row["selected"])
        parent = SiTUExpertSchedule(**row["base"])
        if winner == parent:
            # Do not spend a full pair timing identical plans. Test the fastest
            # new challenger, clearly labelled, without overriding the winner.
            candidates = [
                t
                for t in row["trials"]
                if t["config"]["overlap_scan"].startswith(
                    ("local_", "joint_", "parallel_")
                )
            ]
            challenger = min(candidates, key=lambda t: t["outcome"]["median_ms"])
            selected = SiTUExpertSchedule(**challenger["config"])
        else:
            selected = winner
        assert asdict(selected) != asdict(parent)
        result = study.run(idx, "base", reverse, candidate=selected)
        doc["rows"].append(
            dict(
                index=idx,
                selected=selected == winner,
                reload_s=actual["seconds"],
                **result,
            )
        )
        (root / "paired.json").write_text(
            json.dumps(doc, allow_nan=False, indent=2) + "\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--full", action="store_true")
    a = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        compare(a.root, a.indices, a.reverse, a.full)
