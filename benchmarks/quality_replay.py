"""Independent matched replays of equal-time and deep-search selections."""

import hashlib
import math
import time
from statistics import median

from .search_holdout import adapter_for, best_before


def shortlist(runs, seconds):
    if len(runs) != 2:
        raise ValueError("need a pair")
    for k in (
        "seed",
        "env",
        "family",
        "model",
        "workers",
        "depth",
        "preview",
        "fixed_trials",
        "seconds",
        "auto_workers",
    ):
        if runs[0][k] != runs[1][k]:
            raise ValueError(f"mismatched {k}")
    if runs[0]["context"]["workload"] != runs[1]["context"]["workload"]:
        raise ValueError("mismatched workload")
    picks = {}
    for arm, r in zip(("current", "quality"), runs, strict=True):
        if r["arm"] != arm or r["strategy_errors"] or r["errors"]:
            raise ValueError(f"{arm} search issue")
        if len(r["records"]) != r["fixed_trials"]:
            raise ValueError(f"incomplete {arm} search")
        if any(
            row["eligible"]
            and (
                row.get("screen_only")
                or row["status"] != "ok"
                or row["ms"] is None
                or not 0 < row["ms"] < math.inf
            )
            for row in r["records"]
        ):
            raise ValueError("invalid eligible record")
        for label, t in (("budget", seconds), ("deep", r["seconds"])):
            pick = best_before(r["records"], t)
            if pick is None:
                raise ValueError(f"no eligible {arm} candidate by {t}s")
            picks[arm + "_" + label] = pick
    return picks


def block_order(ids, index):
    # Projected onto any two participants, each block is ABBABAAB or BAABABBA.
    order = list(ids)
    if index in (1, 2):
        order.reverse()
    return order + order[::-1] + order[::-1] + order


def result(picks, blocks):
    ids = list(dict.fromkeys(picks.values()))
    if len(ids) == 1 and not blocks:
        return {
            "ratio": 1.0,
            "decision": "identical",
            "regret": {name: 0.0 for name in picks},
        }
    if len(blocks) != 4:
        raise ValueError("need four complete blocks")
    ratios = []
    normalized = {k: [] for k in ids}
    for i, block in enumerate(blocks):
        if [x["cid"] for x in block] != block_order(ids, i):
            raise ValueError("order mismatch")
        if not all(x["eligible"] and 0 < x["ms"] < math.inf for x in block):
            return {"decision": "unstable"}
        times = {k: median(x["ms"] for x in block if x["cid"] == k) for k in ids}
        ref = times[picks["current_budget"]]
        for k in ids:
            normalized[k].append(times[k] / ref)
        ratios.append(ref / times[picks["quality_budget"]])
    means = {k: median(v) for k, v in normalized.items()}
    best = min(means.values())
    ratio = median(ratios)
    decision = "inconclusive"
    if picks["current_budget"] == picks["quality_budget"]:
        decision = "identical"
    elif ratio >= 1.015 and min(ratios) > 1:
        decision = "quality"
    elif ratio <= 1 / 1.015 and max(ratios) < 1:
        decision = "current"
    return {
        "ratio": ratio,
        "ratios": ratios,
        "decision": decision,
        "regret": {key: 100 * (means[cid] / best - 1) for key, cid in picks.items()},
    }


def compare(case, runs, seconds, out):
    from rtx.autotune.interleaved import collect_capture, repeat_measurement

    from .tuning_regression import metadata, observe, write

    choices = shortlist(runs, seconds)
    env = metadata()
    env["board_hash"] = hashlib.sha256(env.pop("uuid").encode()).hexdigest()
    if env != runs[0]["env"]:
        raise ValueError("replay environment changed")
    picks = {k: v["cid"] for k, v in choices.items()}
    ids = list(dict.fromkeys(picks.values()))
    blocks = []
    if len(ids) > 1:
        observe()
        a = adapter_for({**case, "effort": "balanced"}, out / "cache", runs[0]["seed"])
        captures = {}
        for item in choices.values():
            cid = item["cid"]
            if cid in captures:
                continue
            config = a.deserialize(item["config"])
            if a.config_id(config) != cid or a.rejection(config):
                raise ValueError("replay configuration changed")
            with collect_capture(True) as plans:
                checked = a.evaluate(config)
            if not checked.successful or len(plans) != 1:
                raise RuntimeError(f"failed capture {cid}: {checked.error}")
            captures[cid] = plans[0], checked
        for i in range(4):
            if i:
                time.sleep(4)
            observe()
            block = []
            for cid in block_order(ids, i):
                o = repeat_measurement(*captures[cid])
                if not o.successful:
                    raise RuntimeError(o.error)
                block.append(
                    {
                        "cid": cid,
                        "ms": o.median_ms,
                        "eligible": o.timing_eligible,
                        "status": o.status,
                        "max_error": o.max_abs_error,
                    }
                )
            blocks.append(block)
            observe()
    report = result(picks, blocks)
    write(
        out / "result.json", dict(picks=picks, blocks=blocks, seconds=seconds, **report)
    )
    print(case["model"], report)
