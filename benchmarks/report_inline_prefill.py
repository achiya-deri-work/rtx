"""Recompute full-graph gains from the raw trained E128 timing groups."""

import argparse
import json
from pathlib import Path
from statistics import median

from . import prefill_inline_inputs as inputs
from .report_nvfp4_tail import write

study = inputs.study
base = study.base
DEST = (
    Path(__file__).resolve().parents[1]
    / "docs/nvfp4_goal/quant_prep/inline_gate/prefill"
)
SIZES = (128, 512, 1024)


def read(path):
    return json.loads(path.read_bytes())


def ratio(rows, reverse):
    observations = [base.paired(row, reverse) for row in rows]
    return {
        "speed": median(r["speed"] for r in observations),
        "wins": sum(s > 1 for row in rows for s in row["groups"]),
        "weakest": min(r["min"] for r in observations),
        "us": median(r["nv_p50"] for r in observations),
        "control_us": median(r["other_p50"] for r in observations),
        "p95_us": median(r["nv_p95"] for r in observations),
        "p99_us": median(r["nv_p99"] for r in observations),
    }


def audit(root, i):
    cold, hot, varied = (
        read(root / f"{stem}{i}.json") for stem in ("cold", "timing", "inputs")
    )
    archive = read(study.DEST / "short" / f"timing{i}.json")
    stripes = read(DEST.parents[2] / "stripes" / f"prefstriptiming{i}.json")
    assert stripes["meta"] == archive["meta"] and stripes["router"] == archive["router"]
    assert cold["meta"] == hot["meta"] == varied["meta"] == archive["meta"]
    assert cold["source"] == hot["source"] == varied["origin"]
    assert cold["router"] == hot["router"] == archive["router"]
    assert cold["policy"] == hot["policy"] == archive["policy"]
    assert cold["observations"] == hot["observations"] == varied["observations"]
    assert varied["orders"] == hot["orders"] == list(base.profile.ORDERS)
    assert varied["gap"] == hot["gap"] == 4
    assert varied["replays"] == hot["replays"] == 16
    assert len(varied["telemetry"]) == 2
    assert len(hot["timings"]) == 6 and len(varied["timings"]) == 48
    opt = hot["meta"]["opt"]
    assert opt == ("muon" if i else "adamw")
    fixed, rolling, scores, choices = [], [], [], []
    for n in SIZES:
        key = str(n)
        ref = hot["captures"][key]
        cohort = varied["batches"][key]
        total = 131072 if n == 128 else 524288
        assert ref["equal_batches"] * n == total
        assert cohort["indices"] == list(range(1, total // n, total // n // 64))
        assert len(set(cohort["hashes"])) == 64
        assert varied["outputs"][key] == cohort["compiled"]
        assert set(cohort["compiled"]) == {"prior", "nv", "mx", "bf16", "mixed"}
        assert varied["outputs"][key]["nv"] == varied["outputs"][key]["prior"]
        expected = stripes["captures"] if n == 1024 else archive["captures"][key]
        for k in ("hash", "loss", "accuracy", "targets"):
            assert ref["nv"][k] == ref["prior"][k]
            for name in ("nv", "mx"):
                assert ref[name][k] == expected[name][k]
            assert cohort["scores"]["bf16"][k] == expected["bf16"][k]
        for a, b in zip(
            hot["modes"]["nv"]["plans"], hot["modes"]["prior"]["plans"], strict=True
        ):
            assert a["shared"][key] == b["shared"][key]
            assert b["routed"][key]["gate"] == "short_wide" and b["reuse"][key]
            assert (
                a["routed"][key]["gate"].startswith("inline_") and not a["reuse"][key]
            )
        for name in ("nv", "prior", "mx", "mixed", "bf16"):
            rec = ref[name] if name in ref else cohort["scores"][name]
            assert rec["targets"] == total
            scores.append(
                {
                    "optimizer": opt,
                    "tokens": n,
                    "policy": name,
                    "targets": total,
                    "mib": varied["bytes"][name] / (1 << 20),
                    "loss": rec["loss"],
                    "accuracy": rec["accuracy"],
                }
            )
            if name in ref:
                a, b = cold["modes"][name], hot["modes"][name]
                assert (
                    a["plans"] == b["plans"]
                    and a["bytes"] == b["bytes"] == varied["bytes"][name]
                )
                assert a["calls"][key]["hash"] == b["calls"][key]["hash"]
                if name in ("nv", "prior"):
                    assert len(a["plans"]) == 4
                    gate = {p["routed"][key]["gate"] for p in a["plans"]}
                    reuse = {p["reuse"][key] for p in a["plans"]}
                    assert len(gate) == len(reuse) == 1
                    choices.append(
                        {
                            "optimizer": opt,
                            "tokens": n,
                            "arm": name,
                            "gate": gate.pop(),
                            "reuse": reuse.pop(),
                            "setup_s": a["prep_s"],
                            "first_s": a["calls"][key]["first_s"],
                            "reload_first_s": b["calls"][key]["first_s"],
                            "warm_s": b["calls"][key]["warm_s"],
                        }
                    )
        for control in ("prior", "mx"):
            rows = [
                r for r in hot["timings"] if r["tokens"] == n and r["other"] == control
            ]
            assert len(rows) == 1
            fixed.append(
                {
                    "optimizer": opt,
                    "tokens": n,
                    "control": control,
                    **ratio(rows, bool(i)),
                }
            )
        for candidate, control in (
            ("nv", "prior"),
            ("nv", "mx"),
            ("nv", "bf16"),
            ("mixed", "mx"),
        ):
            names = {f"{n}-{j}-{candidate}" for j in range(4)}
            rows = [
                r
                for r in varied["timings"]
                if r["tokens"] in names and r["other"] == control
            ]
            assert len(rows) == 4 and {r["tokens"] for r in rows} == names
            rolling.append(
                {
                    "optimizer": opt,
                    "tokens": n,
                    "candidate": candidate,
                    "control": control,
                    **ratio(rows, bool(i)),
                }
            )
    return fixed, rolling, scores, choices


def sharing(root, i):
    data = read(root / f"sharing{i}.json")
    rows = []
    for n in SIZES:
        row = data["rows"][str(n)]
        for kind in ("scan", "pack"):
            ratios = []
            values = {"A": [], "B": []}
            for group, order in zip(row["groups"], base.profile.ORDERS, strict=True):
                if i:
                    order = order.translate(str.maketrans("AB", "BA"))
                assert group["order"] == order
                obs = {"A": [], "B": []}
                for key, val in zip(order, group[kind], strict=True):
                    obs[key].append(val)
                    values[key].append(val)
                ratios.append(median(obs["A"]) / median(obs["B"]))
            rows.append(
                {
                    "gpu": i,
                    "tokens": n,
                    "kind": kind,
                    "baseline": row["selected"]["separate"],
                    "chosen": row["selected"][kind],
                    "baseline_us": median(values["A"]),
                    "chosen_us": median(values["B"]),
                    "gain": median(ratios),
                    "minimum": min(ratios),
                    "wins": sum(r > 1 for r in ratios),
                }
            )
    return rows


def report(root, out):
    a, b = (read(root / f"inputs{i}.json") for i in (0, 1))
    assert a["source"] == b["source"] and a["origin"] == b["origin"]
    for n in map(str, SIZES):
        assert a["batches"][n]["hashes"] == b["batches"][n]["hashes"]
    results = [audit(root, i) for i in (0, 1)]
    write(out / "sharing.csv", sharing(root, 0) + sharing(root, 1))
    for name, combined in zip(
        ("fixed", "rotating", "scores", "plans"),
        zip(*results, strict=True),
        strict=True,
    ):
        write(out / f"{name}.csv", combined[0] + combined[1])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=DEST)
    args = p.parse_args()
    report(args.root, args.root)
