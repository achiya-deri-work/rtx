"""Audit promoted runtime winners and independent layer replays."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import geometric_mean, median

from .quality_deployment import AFFINITY, BATCHES, GAP, read_runs
from .quality_promotion import ARMS, SEED
from .quality_regret import summary
from .quality_replay import block_order
from .quality_report import FILES
from .search_learning import write


def cold_audit(folder, record):
    from rtx.autotune.outcomes import TrialOutcome

    journals = {}
    for path in (folder / "cache").rglob("observations.jsonl"):
        observations = [json.loads(line) for line in path.read_text().splitlines()]
        if observations:
            family = observations[0]["family"]
            if family in journals:
                raise ValueError("ambiguous trial journal")
            journals[family] = observations
    evidence = {}
    for path in (folder / "cache/runtime_winners").glob("*/*/*.json"):
        doc = json.loads(path.read_text())
        family = doc["family"]
        info = doc["metadata"]["tuning_evidence"]
        decision = info["winner_decision"] or {}
        if record["case"].get("stock_policy") and not info["finalist_rounds"]:
            decision = {
                "config_id": doc["config_id"],
                "reason": "eligible_minimum",
                **decision,
            }
        confirm = decision.get("confirmation") or {}
        rows = journals[family]
        if len(rows) != info["attempted_trials"]:
            raise ValueError(f"{family} trial count")
        if info.get("timing_fallback") or not 0 < doc["median_ms"] < math.inf:
            raise ValueError("invalid cached winner")
        winner = next(
            (x for x in rows if x["config_id"] == decision["config_id"]), None
        )
        guard = decision.get("assignment_guard", {})
        if decision.get("reason") == "transport_requalified":
            samples = guard["samples_ms"]
            if (
                not guard["promoted"]
                or guard["challenger"] != doc["config"]
                or not any(guard["changes"])
                or len(samples["incumbent"]) != len(samples["challenger"])
                or len(samples["challenger"]) < 4
                or median(samples["challenger"]) != doc["median_ms"]
                or not all(
                    0 < v < math.inf for values in samples.values() for v in values
                )
            ):
                raise ValueError("invalid repaired schedule qualification")
        elif (
            winner is None and decision.get("reason") != "deployment_incumbent_retained"
        ):
            raise ValueError("winner missing from journal")
        if winner and not TrialOutcome.from_dict(winner["outcome"]).timing_eligible:
            raise ValueError("ineligible trial selected")
        strategy = (
            (winner["metadata"].get("probe") or winner["strategy"])
            if winner
            else "deployment incumbent"
        )
        evidence[family] = {
            "id": doc["config_id"],
            "strategy": "repaired" if guard.get("promoted") else strategy,
            "guard_changes": guard.get("changes"),
            "guard_seconds": guard.get("elapsed_s", 0),
            "search_id": decision["config_id"],
            "selected_attempt": rows.index(winner) + 1 if winner else None,
            "first_two": [
                {
                    "elapsed_s": x["elapsed_s"],
                    "strategy": x["strategy"],
                    "ms": x["outcome"]["median_ms"]
                    if TrialOutcome.from_dict(x["outcome"]).timing_eligible
                    else None,
                }
                for x in rows[:2]
            ],
            "trials": len(rows),
            "eligible": sum(
                TrialOutcome.from_dict(x["outcome"]).timing_eligible for x in rows
            ),
            "probes": sum(x["strategy"] == "quality_coverage" for x in rows),
            "status": Counter(x["outcome"]["status"] for x in rows),
            "stop": info.get("admission_stop"),
            "decision": decision["reason"],
            "confirmation": confirm.get("status"),
            "rounds": info["finalist_rounds"],
            "paired_ms": doc["median_ms"],
        }
    if {k: v["id"] for k, v in evidence.items()} != {
        w["family"]: w["config_id"] for w in record["winners"]
    }:
        raise ValueError("cold winner identity changed")
    return {
        "wall": record["wall"],
        "returned": record["returned"],
        "workers": record["workers"],
        "winners": evidence,
        "planning_s": sum(
            (s.get("plan") or {}).get("seconds", 0) for s in record["searches"]
        ),
    }


def timing(blocks, *, arms=ARMS):
    if len(blocks) != 4:
        raise ValueError("incomplete replay")
    per_arm = {a: [] for a in arms}
    for i, b in enumerate(blocks):
        if b["order"] != block_order(arms, i):
            raise ValueError("wrong order")
        if len(b["ms"]) != len(b["order"]) or not all(
            0 < t < math.inf for t in b["ms"]
        ):
            raise ValueError("invalid timing")
        for arm in arms:
            per_arm[arm].append(
                median(v for a, v in zip(b["order"], b["ms"], strict=True) if a == arm)
            )
    ratios = [
        a / b for a, b in zip(per_arm["current"], per_arm["quality"], strict=True)
    ]
    speed = median(ratios)
    decision = "inconclusive"
    if speed >= 1.015 and min(ratios) > 1:
        decision = "win"
    if speed <= 1 / 1.015 and max(ratios) < 1:
        decision = "loss"
    normalized = {
        arm: median(t / ref for t, ref in zip(times, per_arm["current"], strict=True))
        for arm, times in per_arm.items()
    }
    best = min(normalized.values())
    return {
        "ms": {a: median(v) for a, v in per_arm.items()},
        "ratios": ratios,
        "consistent_misses": [
            a
            for a in arms
            if a != "quality"
            if all(
                t / q < 0.98
                for t, q in zip(per_arm[a], per_arm["quality"], strict=True)
            )
        ],
        "speedup": speed,
        "decision": decision,
        "regret": {a: 100 * (v / best - 1) for a, v in normalized.items()},
    }


def checks(data, arm, count=BATCHES):
    batches = data["batches"]
    if len(batches) != count:
        raise ValueError("incomplete batch checks")
    sparse = data["case"]["spec"]["experts"] > 0
    relative = []
    changes = []
    for i, b in enumerate(batches):
        x = b[arm]
        if sparse:
            changes.append(x["changed_tokens"])
        for k in ("relative_l2", "recapture_l2") if i == 1 else ("relative_l2",):
            if len(x[k]) != len(data["tensors"]) or not all(
                0 <= e < math.inf for e in x[k]
            ):
                raise ValueError("missing tensor comparison")
            relative.extend(x[k])
    return {
        "max_l2": max(relative),
        "changed_tokens": sum(changes),
        "valid": max(relative) <= 0.01 and not any(changes),
    }


def score(root, case, *, arms=ARMS):
    index = case["index"]
    data = json.loads((root / f"{index}-replay/result.json").read_text())
    if data["case"] != case or data["gap"] != GAP or data["repeats"] < 1:
        raise ValueError("replay mismatch")
    runs = read_runs(root, case, data["env"], arms=arms)
    cold = {
        arm: cold_audit(root / f"{index}-{arm}", record) for arm, record in runs.items()
    }
    for arm in arms:
        if runs[arm]["level"] != (
            "thorough" if arm == "deep" else case.get("effort", "balanced")
        ):
            raise ValueError("effort mismatch")
        if data["arms"][arm]["resolved"] != {
            f: d["id"] for f, d in cold[arm]["winners"].items()
        }:
            raise ValueError("reload mismatch")
    stats = timing(data["blocks"], arms=arms)
    a, b = (data["arms"][arm]["resolved"] for arm in arms[:2])
    if a == b:
        stats["decision"] = "identical"
    stats["same_affinity"] = a.get(AFFINITY) == b.get(AFFINITY)
    stats["peak_delta_bytes"] = (
        data["arms"]["quality"]["peak_bytes"] - data["arms"]["current"]["peak_bytes"]
    )
    extra = cold["quality"]["wall"] - cold["current"]["wall"]
    gain = stats["ms"]["current"] - stats["ms"]["quality"]
    stats["break_even_calls"] = (
        math.ceil(1000 * max(0, extra) / gain) if gain > 0 and a != b else None
    )
    return dict(
        **data, cold=cold, stats=stats, checks={arm: checks(data, arm) for arm in arms}
    )


def aggregate(rows):
    def flagged(predicate):
        return [r["case"]["index"] for r in rows if predicate(r)]

    eligible = [
        r for r in rows if all(r["checks"][a]["valid"] for a in ("current", "quality"))
    ]
    return {
        "n": len(rows),
        "decision": Counter(r["stats"]["decision"] for r in rows),
        "validated_decisions": Counter(r["stats"]["decision"] for r in eligible),
        "validated_geomean": geometric_mean(r["stats"]["speedup"] for r in eligible)
        if eligible
        else None,
        "budget_miss": flagged(lambda r: r["stats"]["consistent_misses"]),
        "affinity_changed": flagged(lambda r: not r["stats"]["same_affinity"]),
        "no_new_probes": flagged(
            lambda r: (
                not any(w["probes"] for w in r["cold"]["quality"]["winners"].values())
            )
        ),
        "incomplete_confirmation": flagged(
            lambda r: any(
                w["confirmation"] != "complete" or w["rounds"] != 2
                for a in ARMS
                for w in r["cold"][a]["winners"].values()
            )
        ),
        "median_speedup": median(r["stats"]["speedup"] for r in rows),
        "geomean": geometric_mean(r["stats"]["speedup"] for r in rows),
        "unqualified": {
            arm: [r["case"]["index"] for r in rows if not r["checks"][arm]["valid"]]
            for arm in ARMS
        },
        "regret": {
            arm: summary([r["stats"]["regret"][arm] for r in rows]) for arm in ARMS
        },
        "total_cold_s": {a: sum(r["cold"][a]["wall"] for r in rows) for a in ARMS},
        "median_cold_s": {a: median(r["cold"][a]["wall"] for r in rows) for a in ARMS},
    }


def transport_audit(data):
    names = ("current", "quality", "preserve", "experts_only")
    if len(data["blocks"]) != 4 or data["gap"] != GAP:
        raise ValueError("missing paired transport timings")
    medians = {name: [] for name in names}
    for i, block in enumerate(data["blocks"]):
        if block["order"] != block_order(names, i) or not all(
            0 < t < math.inf for t in block["ms"]
        ):
            raise ValueError("invalid paired transport timings")
        for name in names:
            medians[name].append(
                median(
                    t
                    for a, t in zip(block["order"], block["ms"], strict=True)
                    if a == name
                )
            )
    return {
        name: {
            **checks(data, name, count=16),
            "ms": median(times),
            "speedup": median(
                x / y for x, y in zip(medians["current"], times, strict=True)
            ),
            "affected_batches": sum(
                b[name]["changed_tokens"] > 0 for b in data["batches"]
            ),
        }
        for name, times in medians.items()
    }


def collect(root):
    cases = json.loads((root / "panel.json").read_text())
    if [c["index"] for c in cases] != list(range(12)):
        raise ValueError("incomplete panel")
    rows = [score(root, c) for c in cases]
    for row in rows:
        case = row["case"]
        probe = root / f"{case['index']}-transport" / "result.json"
        if probe.exists():
            diag = json.loads(probe.read_text())
            if diag["case"] != case or diag["env"] != row["env"]:
                raise ValueError("different transport experiment")
            row["transport"] = {**diag, "audit": transport_audit(diag)}
        repeat_root = root / f"repeat-{case['board']}"
        ratios = row["stats"]["ratios"]
        row["spread_flag"] = max(ratios) / min(ratios) > 1.02
        path = repeat_root / f"{case['index']}-replay" / "result.json"
        if path.exists():
            repeat = score(repeat_root, case)
            if (
                not row["spread_flag"]
                or repeat["env"] != row["env"]
                or repeat["cold"] != row["cold"]
            ):
                raise ValueError("unexpected repeat or different winner selection")
            row["repeat"] = {k: v for k, v in repeat.items() if k != "cold"}
    boards = {
        b: {r["env"]["board_hash"] for r in rows if r["case"]["board"] == b}
        for b in (0, 1)
    }
    if any(len(v) != 1 for v in boards.values()) or boards[0] == boards[1]:
        raise ValueError("expected one distinct GPU per shard")
    if (
        len(
            {
                json.dumps(
                    {k: v for k, v in r["env"].items() if k != "board_hash"},
                    sort_keys=True,
                )
                for r in rows
            }
        )
        != 1
    ):
        raise ValueError("inconsistent software, source or GPU model")
    return {
        "seed": SEED,
        "assets": {
            k: hashlib.sha256((root / k).read_bytes()).hexdigest() for k in FILES
        },
        "all": aggregate(rows),
        "dense": aggregate([r for r in rows if not r["case"]["spec"]["experts"]]),
        "moe": aggregate([r for r in rows if r["case"]["spec"]["experts"]]),
        "rows": rows,
    }


def restore_panel(root, report):
    """Reconstruct only the workload manifest, never the measured winner caches."""
    data = json.loads(report.read_text())
    if data["seed"] != SEED or data["assets"] != {
        k: hashlib.sha256((root / k).read_bytes()).hexdigest() for k in FILES
    }:
        raise ValueError("frozen artifact or seed mismatch")
    cases = [r["case"] for r in data["rows"]]
    if [c["index"] for c in cases] != list(range(12)):
        raise ValueError("incomplete workload manifest")
    with (root / "panel.json").open("x") as stream:
        json.dump(cases, stream, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--restore-panel",
        action="store_true",
        help="Read a previous report to create panel.json",
    )
    args = parser.parse_args()
    if args.restore_panel:
        restore_panel(args.root, args.output)
    else:
        write(args.output, collect(args.root))
