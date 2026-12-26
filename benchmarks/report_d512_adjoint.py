"""Audit D512 panel runs, classifying individual phase misses even on repeat."""

import csv
import json
from pathlib import Path

from . import report_d512_directions as old
from . import train_d512_adjoint as training

bench = training.bench
study = bench.study
root = study.ROOT / "adjoint"
digest = study.frozen.digest


def audit_pair(file, reference, ref, hashes, control):
    record = json.loads(file.read_text())
    m = ref["setup"]["batch"] * 512
    bench.layer.offsets(m, record["policy"][0])
    if (
        record["identity"]
        != {
            "reference": digest(reference),
            "source": digest(Path(bench.__file__)),
            "implementation": digest(Path(bench.layer.__file__)),
            "board": ref["board"],
            "torch": ref["torch"],
            "trials": hashes,
        }
        or record["tokens"] != m
        or record["verified"] != ["ordinary", "fresh", "zeros"]
    ):
        raise ValueError(("Invalid panel comparison", file))
    data = record["results"][control]
    for group in data["groups"]:
        for row in group:
            if row[0] not in (control, "nv") or len(row) != 4:
                raise ValueError("Invalid arm")
            if row[0] == control:
                row[0] = "mx"
    data["ms"]["mx"] = data["ms"][control]
    low = [min(v) for v in zip(*data["ratios"], strict=True)]
    data.update(
        role="situ",
        tokens=m,
        checks={"mx": record["checks"][control], "nv": record["checks"]["nv"]},
        minimum=low,
        passed=[v >= 1.35 for v in low[:2]],
    )
    results = old.verify(data, "situ", m, ref["setup"]["reverse"])
    if control == "prior":
        # The 1.35 gate applies only to MXFP8. Keep direct speedups separate.
        results = {
            k.replace("mx_", "prior_"): v for k, v in results.items() if "pass" not in k
        }
    return {
        "case": file.stem,
        "control": control,
        "panel": record["policy"][0],
        "corrected": record["policy"][1],
        "stream": record["policy"][2],
        "gu_tile": record["gu_tile"] or "unchanged",
        **results,
    }


def audit_step(reference, ref, plans, hashes):
    name = reference.name
    path = root / "lt" / name
    pair = json.loads((root / name).read_text())
    if pair["gu_tile"]:
        plans["nv"]["situ"]["gu_dw_tile"] = pair["gu_tile"]
    row = json.loads(path.read_text())
    prev = study.ROOT / "lt" / name
    before = json.loads(prev.read_text())
    if (
        row["prior"] != digest(prev)
        or row["selection"] != digest(root / name)
        or row["panel_driver"] != digest(Path(training.__file__))
        or row["setup"]["token_panel"] != pair["policy"]
        or row["models"]["nv"]["plans"]["situ"]["plan"]["gu_dw_tile"]
        != plans["nv"]["situ"]["gu_dw_tile"]
        or [v["algos"] for v in before["solver"]] != [v["algos"] for v in row["solver"]]
        or any(
            row["models"][mode][key] != before["models"][mode][key]
            for mode in ("mx", "nv")
            for key in ("init", "scores", "rng", "end")
        )
    ):
        raise ValueError("Training replay mismatch")
    r = old.timings(reference.stem, path, ref, plans, hashes)
    return {
        **r,
        "old_nv_ms": before["summary"]["nv"]["ms"],
        "mx_peak_mib": row["models"]["mx"]["peak_mib"],
        "old_nv_peak_mib": before["models"]["nv"]["peak_mib"],
        "nv_peak_mib": row["models"]["nv"]["peak_mib"],
    }


def run():
    rows = {"vs_mx": [], "vs_prior": [], "steps": []}
    for name in old.CASES:
        refpath = study.ROOT.parent / (name + ".json")
        ref, plans, hashes = study.frozen.load(refpath, study.ROOT / "trials" / name)
        old.timings(name, study.ROOT / "lt" / refpath.name, ref, plans, hashes)
        for file in sorted(root.glob(name + "*.json")):
            for ctrl in ("mx", "prior"):
                row = audit_pair(file, refpath, ref, hashes, ctrl)
                rows["vs_" + ctrl].append(row)
                print(
                    file.stem,
                    ctrl,
                    *(
                        round(row[k], 4)
                        for k in ("forward", "backward", "backward_min", "joint")
                    ),
                )
        step = audit_step(refpath, ref, plans, hashes)
        rows["steps"].append(step)
        print(
            name,
            round(step["ratio"], 4),
            round(step["b_ms"], 3),
            round(step["nv_peak_mib"] - step["old_nv_peak_mib"], 1),
        )
    for key, records in rows.items():
        with (root / (key + ".csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    with study.perf.batch.mixed.experiment():
        run()
