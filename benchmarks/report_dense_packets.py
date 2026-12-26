"""Audit D512 Philox and split-K training histories and paired timing windows."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from .compare_masked_updates import order, paired
from .report_bidi_targets import TARGET
from .report_e32_stack import distribution, write

KEYS = ["mx", "guard", "packet", "split", "combined"]


def timings(folder, stems=("packets", "pktconfirm"), keys=KEYS, *, exact=False):
    for i, opt in enumerate(("adamw", "muon")):
        archive = json.loads(
            (folder.parent / "zero_guard" / f"zreg{i}.json").read_bytes()
        )
        first = None
        for idx, stem in enumerate(stems):
            labels = keys[stem, i] if isinstance(keys, dict) else keys
            path = folder / f"{stem}{i}.json"
            run = json.loads(path.read_bytes())
            assert run["opt"] == opt and run["width"] == 512
            for field in (
                "device",
                "training",
                "validation",
                "init",
                "torch",
                "screen",
            ):
                assert run[field] == archive[field]
            assert run["reverse"] == ((opt == "muon") ^ bool(idx % 2))
            assert [r["step"] for r in run["checks"]] == [12, 140, 268, 396, 524]
            for key, ref in (("mx", "mx"), ("guard", "guard_both")):
                assert run["history"][key] == archive["history"][ref]
                for actual, prior in zip(run["checks"], archive["checks"], strict=True):
                    assert actual["scores"][key] == prior["scores"][ref]
            if first is None:
                first = run
            if not exact:
                assert run["history"] == first["history"]
                assert run["checks"] == first["checks"]
            assert set(labels) == set(run["history"])
            rows = run["rows"]
            for group in range(4):
                assert [r["key"] for r in rows if r["group"] == group] == order(
                    labels, group, run["reverse"]
                )
            scores = run["checks"][-1]["scores"]
            mx_wall = median(r["wall_ms"] for r in rows if r["key"] == "mx")
            for key in labels:
                if exact and key != "mx":
                    assert run["history"][key] == run["history"]["guard"]
                    assert all(
                        c["scores"][key] == c["scores"]["guard"] for c in run["checks"]
                    )
                assert len(run["history"][key]) == 524
                sample = [r for r in rows if r["key"] == key]
                assert [r["step"] for r in sample] == list(range(44, 525, 32))
                wall = [r["wall_ms"] for r in sample]
                mx = paired(rows, "mx", key)
                guard = paired(rows, "guard", key)
                if key != "mx":
                    assert run["pairs"]["mx_to_" + key] == mx
                yield {
                    "source": path.name,
                    "opt": opt,
                    "key": key,
                    "mean_ms": mean(wall),
                    **distribution(wall, "wall_ms"),
                    "forward_ms": median(r["phase_ms"][0] for r in sample),
                    "backward_ms": median(r["phase_ms"][1] for r in sample),
                    "optimizer_ms": median(r["phase_ms"][2] for r in sample),
                    "peak_mib": run["setup"][key]["peak"] / 2**20,
                    "vs_mx": mx["speed"],
                    "pooled_vs_mx": mx_wall / median(wall),
                    "min_vs_mx": min(mx["groups"]),
                    "vs_guard": guard["speed"],
                    "wins_vs_guard": sum(v > 1 for v in guard["groups"]),
                    "gap_ms": max(0, median(wall) - mx_wall / TARGET),
                    "validation_loss": scores[key][0],
                    "loss_minus_guard": scores[key][0] - scores["guard"][0],
                    "accuracy": scores[key][1],
                }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    write(folder / "updates.csv", list(timings(folder)))
