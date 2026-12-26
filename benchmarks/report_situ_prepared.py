"""Recompute whole-step choices, independent regret and replay checks."""

import argparse
import math
from dataclasses import asdict
from pathlib import Path
from statistics import median

from . import bind_situ_prepared as binding
from . import tune_situ_prepared as model
from . import tune_situ_prepared_layer as layer
from .report_nvfp4_tail import write
from .score_nvfp4_goal import quantile

audit = model.audit
load = audit.load
tune = model.tune
label = model.label
ROOT = model.ROOT

# SHA-256 of each original source map, shared across cards and reloads.
MODEL = "a5742063e0fb95610ec23936c69fb08011bda8d117affe0c1d0a5f036df11e48"


LAYER = {
    5: "4c8a6c9a31f4ed4ffb72b5b6c5e5af8faca55f19d39743ec71dfdce6946f63b1",
    0: "62a3352c54fc03512d3588bcb7ea7b69336c9ee6c2450973280ae0bd5c9d3a30",
}

BINDING = {
    5: "1eca0654c35b8b5d2bc5bad60a41bf0c11e6c2c27e25741a0aada2b1a44faa8e",
    0: "b8e35373ddb224c0401d6e993beb143521f5afd787ea8664685f2d9d0c84d6a8",
}


def selection(cold, warm, work, source, search, confirm, device):
    plans = work.candidates()
    for d, n in ((cold, len(plans)), (warm, 0)):
        assert d["workload"] == asdict(work) and d["device"] == device
        assert d["sources"] == source and d["selection"]["evaluated_trials"] == n
        assert d["selection"]["elapsed_s"] >= 0
    pick = cold["selection"]
    assert warm["selection"]["session_id"] == "cache"
    assert all(
        warm["selection"][k] == pick[k]
        for k in ("config", "context_id", "median_ms", "winner_decision")
    )

    def matched(data):
        assert set(data) == {label(p) for p in plans}
        return {p: data[label(p)] for p in plans}

    win, ratios = tune.select(matched(search))
    _, repeat = tune.select(matched(confirm))
    assert pick["config"] == asdict(win)
    assert pick["median_ms"] == median(map(median, search[label(win)]))
    assert pick["winner_decision"] == {
        "ratios": {tune.stable_id(asdict(p)): r for p, r in ratios.items()}
    }
    best = max(plans, key=lambda p: median(repeat[p]))
    for p in plans:
        samples = [v for g in confirm[label(p)] for v in g]
        yield {
            "experts": work.experts,
            "tokens": work.tokens,
            "optimizer": work.optimizer,
            "uuid": device,
            "schedule": label(p),
            "chosen": p == win,
            "search_over_incumbent": median(ratios[p]),
            "confirm_over_incumbent": median(repeat[p]),
            "confirm_wins": sum(v > 1 for v in repeat[p]),
            "confirm_best": label(best),
            "regret_pct": 100 * (median(repeat[best]) / median(repeat[p]) - 1),
            **{f"p{i}_ms": quantile(samples, i / 100) for i in (50, 95, 99)},
            "search_s": pick["elapsed_s"],
            "reload_ms": warm["selection"]["elapsed_s"] * 1000,
        }


def trajectory(d, ref):
    assert d["history"] == ref["history"]["packed"] and not d["repairs"]
    out = []
    for row, scores in zip(ref["records"], d["scores"], strict=True):
        packed = row["packed"]["scores"]
        assert set(scores) == set(packed)
        for split, score in scores.items():
            assert score == packed[split]["native"]
            mx = row["baseline"]["scores"][split]["native"]
            out.append(
                {
                    "optimizer": d["opt"],
                    "seed": d["seed"],
                    "step": row["step"],
                    "split": split,
                    "nv_loss": score[0],
                    "mx_loss": mx[0],
                    "nv_accuracy_pct": score[1] * 100,
                    "mx_accuracy_pct": mx[1] * 100,
                }
            )
    return out


def model_rows(root, opt, check_data):
    cold, warm = [load(root / f"{opt}_{k}.json") for k in ("cold", "722")]
    for d, seed in ((cold, 721), (warm, 722)):
        ref = load(model.h.ROOT / f"{opt}{seed}.json")
        audit.audit(ref, opt, seed, check_data, archived=True)
        assert all(
            d[k] == ref[k] for k in ("device", "torch", "hashes", "seed", "init", "opt")
        )
    assert (
        len(cold["equal"]) == 9
        and len(set(cold["equal"])) == 1
        and cold["equal"][0] > 10**9
    )
    work = tune.PreparedWorkload(32768, 768, 128, opt, 4)
    return list(
        selection(
            cold,
            warm,
            work,
            audit.report_sources(cold["sources"], MODEL, model.sources),
            cold["search"],
            cold["confirm"],
            ref["device"],
        )
    ), trajectory(warm, ref)


def layer_samples(d, work, reverse):
    assert d["reverse"] == reverse and len(d["groups"]) == 4
    plans = work.candidates()
    result = {label(p): [[] for _ in range(4)] for p in plans}
    assert result.keys() == d["setup"].keys()
    for setup in d["setup"].values():
        assert setup["seconds"] > 0 and setup["bytes"] > 0 and len(setup["checks"]) == 5
        assert all(0.85 < c <= 1.0001 and 0 <= e < 0.6 for c, e in setup["checks"])
    for i, g in enumerate(d["groups"]):
        assert [k for k, _ in g] == [label(p) for p in layer.order(plans, i, reverse)]
        for k, ms in g:
            assert (
                len(ms) == 4
                and all(0 < v < math.inf for v in ms)
                and abs(sum(ms[:3]) - ms[3]) < 1e-5
            )
            result[k][i].append(ms[3])
    return result


def resident_row(d, warm, work, idx, reverse):
    assert d["device"] == warm["device"] and d["workload"] == asdict(work)
    assert d["sources"] == audit.report_sources(
        d["sources"], BINDING[idx], lambda: binding.sources(idx)
    )
    assert d["context_id"] == warm["selection"]["context_id"]
    cached = label(tune.PreparedSchedule(**warm["selection"]["config"]))
    assert d["cached"] == cached and d["setup_s"] > 0 and d["bind_s"] > 0
    search = layer_samples(d["search"], work, reverse)
    winner, _ = tune.select({cached: search[cached], **search})
    assert d["winner"] == winner
    confirm = layer_samples(d["confirm"], work, not reverse)
    _, ratios = tune.select(confirm)
    rates = {k: median(v) for k, v in ratios.items()}
    best = max(rates, key=rates.get)
    return {
        "tokens": work.tokens,
        "uuid": d["device"],
        "cached": cached,
        "bound": winner,
        "confirm_best": best,
        "cached_regret_pct": 100 * (rates[best] / rates[cached] - 1),
        "bound_regret_pct": 100 * (rates[best] / rates[winner] - 1),
        "confirm_over_incumbent": rates[winner],
        "setup_s": d["setup_s"],
        "bind_s": d["bind_s"],
    }


def report(root, check_data=False):
    residents = []
    rows = []
    scores = []
    devices = set()
    for i, opt in enumerate(("adamw", "muon")):
        trials, learning = model_rows(root, opt, check_data)
        rows.extend(trials)
        scores.extend(learning)
        uuid = trials[0]["uuid"]
        devices.add(uuid)
        for idx, tokens in ((5, 4096), (0, 8192)):
            work = tune.PreparedWorkload(tokens, 512, 32, "adamw", 1)
            folder = root / f"e32_{tokens}_{i}"
            cold, warm = [load(folder / f"{k}.json") for k in ("cold", "reload")]
            rows.extend(
                selection(
                    cold,
                    warm,
                    work,
                    audit.report_sources(
                        cold["sources"], LAYER[idx], lambda idx=idx: layer.sources(idx)
                    ),
                    layer_samples(cold, work, bool(i)),
                    layer_samples(warm, work, not i),
                    uuid,
                )
            )
            residents.append(
                resident_row(load(folder / "bound.json"), warm, work, idx, bool(i))
            )
    assert len(devices) == 2
    write(root / "resident.csv", residents)
    write(root / "schedules.csv", rows)
    write(root / "learning.csv", scores)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=ROOT)
    p.add_argument("--verify-data", action="store_true")
    a = p.parse_args()
    for r in report(a.folder, a.verify_data):
        if r["chosen"]:
            print(
                r["experts"],
                r["tokens"],
                r["optimizer"],
                r["schedule"],
                round(r["regret_pct"], 3),
            )
