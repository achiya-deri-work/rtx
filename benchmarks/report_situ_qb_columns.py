"""Audit expert-major pricing and amortized expert refresh on E128."""

import argparse
import json
from pathlib import Path
from statistics import median

from . import live_situ_qb_columns as task
from .report_nvfp4_tail import write
from .score_nvfp4_goal import quantile

pair = task.pair
ROOT = Path("docs/nvfp4_goal/price_layout")


def samples(row, label, values):
    assert min(values) > 0
    row[label + "_n"] = len(values)
    for q in (50, 95, 99):
        row[f"{label}_p{q}"] = quantile(values, q / 100)


def audit_refresh(doc, ref):
    opt, key = doc["opt"], doc["key"]
    for field in ("device", "torch", "validation", "data", "opt"):
        assert doc[field] == ref[field]
    assert doc["history"] == ref["history"][:300]
    rows = doc["rows"]
    assert len(rows) == 12
    for i, row in enumerate(rows):
        step = (1 + i // 4) * 100
        assert row["step"] == step and row["reverse"] == bool(i % 2)
        assert row["mismatches"] == row["max_delta"] == [0, 0]
        assert (
            row["refresh"]["score"]
            == row["base"]["score"]
            == pair.expected(ref, key, step)
        )
    result = {
        "opt": opt,
        "training": key,
        "setup_s": doc["setup_s"],
        "added_mib": doc["extra"] / 2**20,
        "speed": median(r["base"]["ms"] / r["refresh"]["ms"] for r in rows),
        "saving_us_per_update": 10
        * median(r["base"]["ms"] - r["refresh"]["ms"] for r in rows),
    }
    for name in ("base", "refresh"):
        samples(result, name + "_ms", [r[name]["ms"] for r in rows])
    return result


def audit_same(doc, ref):
    assert doc["routing"] == pair.signature(Path(task.qb.__file__))
    assert doc["warps"] == 8 and all(
        doc["plans"][k] > 0 for k in ("separate", "publish")
    )
    assert (
        doc["steps"],
        doc["tokens"],
        doc["experts"],
        doc["repeats"],
        doc["gap_s"],
    ) == (524, 32768, 128, 32, 4)
    assert (
        doc["history"]["separate"] == doc["history"]["publish"] == ref["history"][:524]
    )
    assert (
        doc["init"] == ref["initial"]
        and doc["device"] == ref["device"]
        and doc["torch"] == ref["torch"]
    )
    assert [c["step"] for c in doc["checks"]] == [12, 140, 268, 396, 524]
    for c in doc["checks"]:
        assert c["validation"]["separate"] == c["validation"]["publish"]
    assert len(doc["groups"]) == 4
    results = []
    for j, phase in enumerate(("forward", "backward", "optimizer", "update")):
        row = {"opt": doc["opt"], "phase": phase}
        split = []
        for key in ("separate", "publish"):
            vals = (
                [r[j] for r in doc["phase_ms"][key]]
                if j < 3
                else [v for group in doc["groups"] for v in group[key]]
            )
            assert len(vals) == 16
            samples(row, key + "_ms", vals)
            split.append([median(vals[i : i + 4]) for i in range(0, 16, 4)])
        ratios = [b / t for b, t in zip(*split, strict=True)]
        row["speed"] = 1 / median(1 / r for r in ratios)
        for i, ratio in enumerate(ratios):
            row[f"group{i + 1}"] = ratio
        if j == 3:
            assert ratios == doc["ratios"] and abs(doc["gain"] - row["speed"]) < 1e-8
        results.append(row)
    return results


def report(root):
    def read(name):
        return json.loads((root / f"{name}.json").read_text())

    refreshed, screen, same, full = [], [], [], []
    for i, opt in enumerate(("adamw", "muon")):
        refs = {k: pair.control.study.load(v) for k, v in pair.paths(opt).items()}
        for prefix in ("fresh", "freshcross"):
            data = read(prefix + str(i))
            assert data["opt"] == opt
            refreshed.append(audit_refresh(data, refs[data["key"]]))
        data = read("qb" + str(i))
        assert (
            data["device"] == refs["nv"]["device"]
            and data["torch"] == refs["nv"]["torch"]
        )
        assert data["tested"] == ["random", "rounded", "zero", "scaled", "probability"]
        for k, values in data["us"].items():
            assert len(values) == 20
            row = {
                "gpu": i,
                "warps": int(k),
                "speed": median(data["us"]["0"]) / median(values),
            }
            samples(row, "us", values)
            screen.append(row)
        doc = read("qblive" + str(i))
        task.live.report.audit(doc, opt)
        assert doc["plans"] > 0 and doc["warps"] == 8
        assert doc["routing"] == pair.signature(Path(task.qb.__file__))
        assert doc["driver"] == pair.signature(Path(task.__file__))
        assert doc["fusion"] == task.live.signatures()
        for clock in ("gpu_ms", "train_ms", "wall_ms"):
            full.append(task.live.report.by_clock(doc, clock))
        same.extend(audit_same(read("qbsame" + str(i)), refs["nv"]))
    assert (
        {r["training"] for r in refreshed[:2]}
        == {r["training"] for r in refreshed[2:]}
        == {"mx", "nv"}
    )
    for filename, records in (
        ("refresh", refreshed),
        ("screen", screen),
        ("same", same),
        ("timing", full),
    ):
        write(root / (filename + ".csv"), records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=ROOT)
    report(p.parse_args().root)
