"""Verify complete-update D1024 save decisions and compute paired differences."""

import argparse
import json
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from statistics import median

from .report_dense_eden_stack import ROOT, reference_dir
from .report_e32_stack import ORDERS, distribution, ratio
from .report_e32_traces import write

FOLDER = ROOT / "stack1024"
KEYS = ("archive", "neither", "qkv", "out", "both")


def validate(doc, opt):
    src = (FOLDER / f"{opt}.json").read_bytes()
    assert doc["source"] == sha256(src).hexdigest()
    ref = json.loads(src)["train"]
    assert all(doc[k] == ref[k] for k in ("device", "opt", "torch"))
    archive = json.loads((reference_dir(1024, opt) / "plans.json").read_bytes())
    assert doc["schedules"]["archive"] == {
        k: archive[k]["nv"] for k in ("qkv", "out", "situ")
    }
    tuned = {r["key"]: r["plan"] for r in ref["tuning"][:3]}
    assert doc["chosen"] in KEYS[1:] and doc["schedules"][doc["chosen"]] == tuned
    for key in KEYS:
        if key != "archive":
            plan = doc["schedules"][key]
            assert plan["situ"] == tuned["situ"]
            for role in ("qkv", "out"):
                assert plan[role] == dict(tuned[role], prepack=key in (role, "both"))
        assert doc["history"][key] == ref["history"]["B"][:524]
        assert doc["setup"][key]["peak"] >= doc["setup"][key]["resident"] > 0
    assert [c["step"] for c in doc["checks"]] == [12, 140, 268, 396, 524]
    assert all(
        0 < c["scores"][0] < float("inf") and 0 <= c["scores"][1] <= 1
        for c in doc["checks"]
    )
    rows = doc["rows"]
    assert len(rows) == 80
    for key in KEYS:
        assert [r["step"] for r in rows if r["key"] == key] == list(range(44, 525, 32))
    for a, b in combinations(KEYS, 2):
        pair = f"{a}_to_{b}"
        groups = []
        for g, order in enumerate(ORDERS):
            trial = [r for r in rows if r["group"] == g and r["key"] in (a, b)]
            assert [r["key"] for r in trial] == [
                a if (t == "A") ^ (opt == "muon") else b for t in order
            ]
            ma, mb = [
                median(r["wall_ms"] for r in trial if r["key"] == k) for k in (a, b)
            ]
            groups.append(ma / mb)
        assert doc["pairs"][pair] == {"groups": groups, "speed": ratio(groups)}


def summarize(doc, opt):
    validate(doc, opt)
    for k in KEYS:
        arm = [r for r in doc["rows"] if r["key"] == k]
        phases = [r["phase_ms"] for r in arm]
        base = [r for r in doc["rows"] if r["key"] == "archive"]
        groups = [
            median(r["wall_ms"] for r in base if r["group"] == g)
            / median(r["wall_ms"] for r in arm if r["group"] == g)
            for g in range(4)
        ]
        yield {
            "opt": opt,
            "policy": k,
            "chosen": k == doc["chosen"],
            "speed": ratio(groups),
            "min": min(groups),
            "max": max(groups),
            **distribution([r["wall_ms"] for r in arm], "wall_ms"),
            **distribution([r["gpu_ms"] for r in arm], "gpu_ms"),
            **{
                name + "_ms": median(p[i] for p in phases)
                for i, name in enumerate(("fwd", "bwd", "optimizer"))
            },
            "resident_mib": doc["setup"][k]["resident"] / 2**20,
        }


def run(folder):
    rows = []
    for opt in ("adamw", "muon"):
        doc = json.loads((folder / f"{opt}.saves.json").read_bytes())
        rows.extend(summarize(doc, opt))
    write(folder / "saves.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=FOLDER)
    run(p.parse_args().folder)
