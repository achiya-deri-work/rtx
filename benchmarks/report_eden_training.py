"""Reject unmatched training rows and summarize precision gaps by variant."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median


def read(path):
    result = json.loads(path.read_text())
    records = result["records"]
    assert records[0]["step"] == 0 and records[-1]["step"] == result["steps"], path
    assert result["train_hash"] != result["validation_hash"]
    return result


def compare(control, candidate):
    for key in (
        "init_hash",
        "train_hash",
        "tokens_hash",
        "validation_hash",
        "seed",
        "steps",
        "seq",
        "batch",
        "params",
        "optimizer",
        "width",
    ):
        if control[key] != candidate[key]:
            raise ValueError((key, control[key], candidate[key]))
    for key, default in (("prenorm", "rms"), ("qk_norm", True), ("sink", False)):
        if control.get(key, default) != candidate.get(key, default):
            raise ValueError("Mismatched " + key)
    if control["records"][0]["common"] != candidate["records"][0]["common"]:
        raise ValueError("Initial BF16 readout mismatch")
    c = control["records"][-1]
    n = candidate["records"][-1]
    return {
        "seed": control["seed"],
        "mx_loss": c["native"]["loss"],
        "nv_loss": n["native"]["loss"],
        "loss_gap": n["native"]["loss"] - c["native"]["loss"],
        "accuracy_gap_pp": 100 * (n["native"]["accuracy"] - c["native"]["accuracy"]),
        "common_gap": n["common"]["loss"] - c["common"]["loss"],
        "mx_peak_gib": max(row["peak_allocated"] for row in control["records"][2:])
        / 2**30,
        "nv_peak_gib": max(row["peak_allocated"] for row in candidate["records"][2:])
        / 2**30,
        "mx_tps": median(row["tokens_per_second"] for row in control["records"][2:]),
        "nv_tps": median(row["tokens_per_second"] for row in candidate["records"][2:]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    rows = []
    for path in sorted(a.folder.rglob("fixed-*.json")):
        nv = read(path)
        mx = read(path.with_name("mx-" + path.name.split("-")[-1]))
        result = compare(mx, nv)
        variant = str(path.parent.relative_to(a.folder))
        data = {"variant": "rms" if variant == "." else variant, **result}
        base = path.with_name("bf16-" + path.name.split("-")[-1])
        data["bf16_loss"] = None
        if base.exists():
            ctrl = read(base)
            compare(ctrl, nv)
            data["bf16_loss"] = ctrl["records"][-1]["native"]["loss"]
        rows.append(data)
    with (a.folder / "matched.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for variant in sorted({r["variant"] for r in rows}):
        sample = [r for r in rows if r["variant"] == variant]
        print(
            variant,
            len(sample),
            *(
                round(mean(r[k] for r in sample), 5)
                for k in (
                    "mx_loss",
                    "nv_loss",
                    "loss_gap",
                    "accuracy_gap_pp",
                    "common_gap",
                )
            ),
        )


if __name__ == "__main__":
    main()
