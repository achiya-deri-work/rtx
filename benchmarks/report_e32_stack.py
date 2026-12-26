"""Check the matched E32 stack studies and rebuild per-phase latency tables."""

import argparse
import csv
import json
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import median

from .score_nvfp4_goal import quantile

ORDERS = ("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")


def ratio(groups):
    return 1 / median([1 / g for g in groups])


def distribution(values, name):
    assert len(values) == 16 and all(isfinite(x) and x > 0 for x in values)
    return {f"{name}_p{q}": quantile(values, q / 100) for q in (50, 95, 99)}


def verify(doc, raw):
    s = json.loads(raw)
    assert doc["screen_hash"] == sha256(raw).hexdigest()
    assert doc["tokens"] == s["tokens"] and doc["device"] == s["device"]
    return s


def updates(data, raw, *, steps=524, params=49106700):
    s = verify(data, raw)
    assert data["stack"] == s["selected"] and data["torch"] == s["torch"]
    assert data["registered"] and not data["generic"] and data["depth"] == 6
    assert data["steps"] == steps and data["params"] == params
    assert steps > 12 and (steps - 12) % 16 == 0
    n = data["tokens"]
    assert data["shape"] == [32, n // 8, 4, 512, 128]
    control = data["control"]
    assert control in ("prior", "mx")
    assert data["orders"] == [
        o.translate(str.maketrans("AB", "BA")) if data["reverse"] else o for o in ORDERS
    ]
    assert len(data["groups"]) == 4
    assert [c["step"] for c in data["checks"]] == list(
        range(12, steps + 1, (steps - 12) // 4)
    )
    if control == "prior":
        assert data["history"]["prior"] == data["history"]["publish"]
        assert all(
            c["validation"]["prior"] == c["validation"]["publish"]
            for c in data["checks"]
        )
        assert data["plans"]["prior"] == data["plans"]["publish"]
    else:
        assert data["plans"]["mx"]["mx"] == data["mx"]
    summary = {"tokens": n, "optimizer": data["opt"], "control": control}
    for key, label in ((control, "ref"), ("publish", "nv")):
        if key != "mx" and data.get("nv_scope") == "projections":
            assert not data["counts"] and data["plans"][key] == data["plans"]["mx"]
        elif key != "mx":
            assert data["counts"][key] == {
                "routed": 6,
                "gate": 6,
                "down": 6,
                "bytes": 6 * 1152 * n,
            }
        assert len(data["history"][key]) == steps
        assert all(isfinite(v) for row in data["history"][key] for v in row)
        assert all(len(g[key]) == 4 for g in data["groups"])
        samples = [v for g in data["groups"] for v in g[key]]
        summary.update(distribution(samples, label + "_ms"))
        summary[label + "_ktps"] = n / median(samples)
        summary[label + "_setup_s"] = data["setup"][key]["seconds"]
        summary[label + "_peak_mib"] = data["setup"][key]["peak_extra_bytes"] / 2**20
        summary[label + "_resident_mib"] = data["resident_bytes"][key] / 2**20
        phases = data["phase_ms"][key]
        for name, values in zip(
            ("f", "b", "opt"), zip(*phases, strict=True), strict=True
        ):
            summary.update(distribution(values, f"{label}_{name}_ms"))
        summary[label + "_loss"], summary[label + "_acc"] = data["checks"][-1][
            "validation"
        ][key]
    ratios = [median(g[control]) / median(g["publish"]) for g in data["groups"]]
    assert ratios == data["ratios"] and ratio(ratios) == data["gain"]
    return {
        **summary,
        "paired": ratio(ratios),
        "weakest": min(ratios),
        "pooled": summary["ref_ms_p50"] / summary["nv_ms_p50"],
    }


def layers(data, raw):
    verify(data, raw)
    assert set(data["results"]) == {"out", "qkv", "shared"}
    for role, r in data["results"].items():
        assert r["replays_per_sample"] == 12
        assert all(
            c > 0.85 and 0 <= err < 0.6
            for checks in r["checks"].values()
            for c, err in checks
        )
        labels = ("mx", "nv") if data["reverse"] else ("nv", "mx")
        for g, o in zip(r["groups"], ORDERS, strict=True):
            assert [t[0] for t in g] == [labels[int(x == "B")] for x in o]
        for idx, phase in enumerate(("forward", "backward", "joint"), start=1):
            row = {"tokens": data["tokens"], "role": role, "phase": phase}
            grouped = {}
            for key in labels:
                grouped[key] = [
                    [1000 * x[idx] for x in g if x[0] == key] for g in r["groups"]
                ]
                row.update(
                    distribution([v for g in grouped[key] for v in g], key + "_us")
                )
            ratios = [
                median(a) / median(b)
                for a, b in zip(grouped["mx"], grouped["nv"], strict=True)
            ]
            assert abs(ratio(ratios) - r["speed"][idx - 1]) < 1e-8
            assert abs(min(ratios) - r["worst"][idx - 1]) < 1e-8
            yield {
                **row,
                "paired": ratio(ratios),
                "weakest": min(ratios),
                "pooled": row["mx_us_p50"] / row["nv_us_p50"],
            }


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def report(root):
    totals = []
    phases = []
    for i in (0, 1):
        raw = (root / f"stack{i}.json").read_bytes()
        docs = [
            json.loads((root / f"stack{k}adamw{i}.json").read_bytes())
            for k in ("prior", "mx")
        ]
        a, b = docs
        assert a["control"] == "prior" and b["control"] == "mx"
        for key in ("init", "data", "validation", "opt", "seed", "preparation"):
            assert a[key] == b[key]
        assert a["history"]["publish"] == b["history"]["publish"]
        assert [c["validation"]["publish"] for c in a["checks"]] == [
            c["validation"]["publish"] for c in b["checks"]
        ]
        docs.append(json.loads((root / f"stackmxmuon{i}.json").read_bytes()))
        assert docs[-1]["opt"] == "muon" and docs[-1]["control"] == "mx"
        for key in ("init", "data", "validation", "seed", "preparation"):
            assert a[key] == docs[-1][key]
        assert a["opt"] == "adamw" and a["tokens"] == 4096 * (i + 1)
        trials = json.loads((root / f"stack{i}.trials.json").read_bytes())
        for role in ("qkv", "out"):
            rows = trials[role]
            for phase in ("forward", "backward"):
                assert len([r for r in rows if r["phase"] == phase]) == 8
            joint = [r for r in rows if r["phase"] == "training" and r["eligible"]]
            assert len(joint) == 1
            plan = joint[0]["config"]
            assert (
                not plan["prepack"]
                and [plan[k] for k in ("fwd", "dx", "dw", "parallel")]
                == a["stack"][role + "nv"]
            )
        totals.extend(updates(d, raw) for d in docs)
        phases.extend(layers(json.loads((root / f"layers{i}.json").read_bytes()), raw))
    write(root / "updates.csv", totals)
    write(root / "layers.csv", phases)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
