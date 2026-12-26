"""Recompute the short-capacity E128 timing, validation and tuning checks."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from . import situ_short_bank as trial
from .report_nvfp4_tail import write


def check(root, i):
    opt = ("adamw", "muon")[i]
    old = json.loads((trial.DEST / f"timing{i}.json").read_bytes())
    cold = json.loads((root / f"cold{i}.json").read_bytes())
    data = json.loads((root / f"timing{i}.json").read_bytes())
    for k in ("meta", "policy", "router"):
        assert cold[k] == data[k] == old[k]
    assert cold["source"] == data["source"]
    assert cold["observations"] == data["observations"]
    assert (
        data["gap"] == 4
        and data["replays"] == 16
        and data["orders"] == list(trial.base.profile.ORDERS)
    )
    assert data["modes"]["nv"]["plans"] == cold["modes"]["nv"]["plans"]
    assert set(data["modes"]) == {"prior", "nv", "mx", "bf16"}
    assert data["meta"]["opt"] == opt
    assert len(data["modes"]["nv"]["plans"]) == 4
    assert data["modes"]["nv"]["bytes"] == cold["modes"]["nv"]["bytes"]
    assert [x["hash"] for x in data["modes"]["nv"]["calls"]] == [
        x["hash"] for x in cold["modes"]["nv"]["calls"]
    ]
    rows = []
    sizes = {shape[1] for shape in trial.SHAPES}
    assert {(r["tokens"], r["other"]) for r in data["timings"]} == {
        (n, x) for n in sizes for x in ("prior", "mx", "bf16")
    }
    assert len(data["timings"]) == 3 * len(sizes)
    for item in data["timings"]:
        row = trial.base.paired(item, bool(i))
        rows.append({"optimizer": opt, **row})
    validation = []
    for mode, rec in data["modes"].items():
        ref = "nv" if mode == "prior" else mode
        original = old["modes"][ref]
        assert rec["bytes"] == original["bytes"]
        assert [tuple(v["shape"]) for v in rec["calls"]] == list(trial.SHAPES)
        for call in rec["calls"]:
            n = call["shape"][1]
            expected = next(v for v in original["calls"] if v["shape"] == call["shape"])
            assert expected["hash"] == call["hash"]
            if mode in ("prior", "nv"):
                for p, w in zip(rec["plans"], original["plans"], strict=True):
                    for k in ("shared", "reuse", "routed"):
                        if mode == "nv" and k == "routed":
                            assert p[k][str(n)] == {
                                **w[k][str(n)],
                                "gate": "short_wide",
                            }
                        else:
                            assert p[k][str(n)] == w[k][str(n)]
            cap = data["captures"][str(n)][mode]
            for k in ("hash", "loss", "accuracy", "targets"):
                assert cap[k] == old["captures"][str(n)][ref][k]
            validation.append(
                {
                    "optimizer": opt,
                    "tokens": n,
                    "mode": mode,
                    "first_s": call["first_s"],
                    "second_s": call["second_s"],
                    "storage_bytes": rec["bytes"],
                    **cap,
                }
            )
    return rows, validation


def trials(root, i):
    cache = root / f"cache{i}"
    prior = json.loads((trial.DEST / f"timing{i}.json").read_bytes())["observations"]
    expected = json.loads((root / f"cold{i}.json").read_bytes())["observations"]
    assert trial.cache_signature(cache) == expected
    key = "frozen_situ/observations.jsonl"
    assert {k for k in expected if prior.get(k) != expected[k]} == {key}
    raw = (cache / key).read_bytes().splitlines(keepends=True)
    assert sha256(b"".join(raw[:-14])).hexdigest() == prior[key]
    rows = []
    for line in raw[-14:]:
        rec = json.loads(line)
        f = rec["features"]
        result = rec["outcome"]
        assert result["status"] == "ok"
        rows.append(
            {
                "optimizer": ("adamw", "muon")[i],
                "tokens": int(f["context.workload.shape[0]"]),
                "family": rec["family"],
                "plan": json.dumps(rec["config"], sort_keys=True),
                "median_us": 1000 * result["median_ms"],
                "compile_ms": result["compile_ms"],
            }
        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    results = [check(a.root, i) for i in (0, 1)]
    write(a.root / "latency.csv", results[0][0] + results[1][0])
    write(a.root / "scores.csv", results[0][1] + results[1][1])
    if (a.root / "cache0").exists():
        write(a.root / "trials.csv", trials(a.root, 0) + trials(a.root, 1))
