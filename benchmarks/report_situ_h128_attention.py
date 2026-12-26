"""Audit paired QK, attention precision and direct QKV gradient packing."""

from math import isfinite
from statistics import median

from .report_situ_h128_batch import ROOT as BASE
from .report_situ_h128_batch import check, load
from .report_situ_h128_front import save
from .score_nvfp4_goal import quantile

ROOT = BASE / "attention"
ORDERS = ("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")


def verify(run, ref, core, winner=None):
    e = ref["experts"]
    check(run, e, 32768, panel=128)
    assert run["reference"] == f"hpool{e}x32panel.json"
    for field in (
        "data",
        "validation",
        "bank",
        "nv",
        "selected",
        "front",
        "init",
        "schedule",
        "device",
        "cuda",
        "torch",
    ):
        assert run[field] == ref[field], field
    assert run["paired"] is True and run["core"] == core
    assert run["deterministic"] is (core in ("det", "packed"))
    if core != "mx":
        assert run["plan"] is None and winner is None
        return
    d = run["bank"][3]
    shape = [32768, d // 64, 64]
    stride = [d, 64, 1]
    signature, plan = run["plan"]
    assert signature == [
        0,
        shape,
        shape,
        stride,
        stride,
        [3 * d, 64, 1],
        64,
        512,
        512,
        True,
        None,
        None,
        [True] * 3,
        False,
        None,
        False,
    ]
    assert winner["config"]["profile"] == [[[512] * 64, [512] * 64]]
    trials = winner["metadata"]["trials"]
    assert len(trials) == 31 and run["search_s"] > 0
    assert trials[str(winner["config"]["plan"])][0]["indices"] == plan
    for (trial,) in trials.values():
        assert len(trial["errors"]) == 4 and max(trial["errors"]) < 0.001
        assert all(t > 0 for t in trial["timing"]["median_us"].values())


def row(run, core, k):
    samples = [t for group in run["groups"] for t in group[k]]
    f, b, u = map(median, zip(*run["phase_ms"][k], strict=True))
    loss, acc = run["checks"][-1]["validation"][k]
    return {
        "experts": run["experts"],
        "variant": core,
        "arm": k,
        "p50_ms": median(samples),
        "p95_ms": quantile(samples, 0.95),
        "p99_ms": quantile(samples, 0.99),
        "targets_s": round(1000 * run["tokens"] / median(samples)),
        "forward_ms": f,
        "backward_ms": b,
        "clip_update_ms": u,
        "joint_ms": median(a + b for a, b, _ in run["phase_ms"][k]),
        "resident_mib": run["resident_bytes"][k] / 2**20,
        "setup_peak_extra_mib": run["setup"][k]["peak_extra_bytes"] / 2**20,
        "arm_setup_s": run["setup"][k]["seconds"],
        "shared_search_s": run.get("search_s", 0),
        "loss": loss,
        "accuracy": acc,
    }


def preparation(probe, ref):
    assert probe["tokens"] == 32768 and probe["width"] == ref["bank"][3]
    assert probe["device"] == ref["device"] and probe["torch"] == ref["torch"]
    assert probe["exact"] is True and probe["calls"] == 32
    assert probe["orders"] == list(ORDERS)
    samples = {"A": [], "B": []}
    ratios = []
    for group, order in zip(probe["groups_us"], ORDERS, strict=True):
        assert len(group) == 8 and all(0 < t and isfinite(t) for t in group)
        med = []
        for label, values in samples.items():
            group_times = [t for k, t in zip(order, group, strict=True) if k == label]
            values.extend(group_times)
            med.append(median(group_times))
        ratios.append(med[0] / med[1])
    assert probe["median_us"] == {k: median(t) for k, t in samples.items()}
    a, b = map(median, samples.values())
    return {
        "experts": ref["experts"],
        "separate_us": a,
        "packed_us": b,
        "ratio": a / b,
        "worst": min(ratios),
        "best": max(ratios),
        "four_block_saving_ms": 4 * (a - b) / 1000,
    }


def report(root=ROOT):
    times, ratios, probes = [], [], []
    for e in (64, 128):
        ref = load(root.parent / f"hpool{e}x32panel.json")
        check(ref, e, 32768, panel=128)
        probes.append(preparation(load(root / f"prep{e}.json"), ref))
        det = load(root / f"hat{e}det.json")
        for core in ("original", "det", "sdpa", "mx", "packed"):
            run = ref
            if core != "original":
                run = load(root / f"hat{e}{core}.json")
                winner = load(root / f"plan{e}.json") if core == "mx" else None
                verify(run, ref, core, winner)
            if core == "packed":
                for key in ("checks", "history"):
                    assert run[key] == det[key], key
            mx, nv = [row(run, core, k) for k in ("mx", "publish")]
            times.extend((mx, nv))
            ratios.append(
                {
                    "experts": e,
                    "variant": core,
                    "median": mx["p50_ms"] / nv["p50_ms"],
                    "worst": min(run["ratios"]),
                    "best": max(run["ratios"]),
                    "fwd_bwd": mx["joint_ms"] / nv["joint_ms"],
                    "remaining_ms": nv["p50_ms"] - mx["p50_ms"] / 1.30,
                    "val_loss_gap": nv["loss"] - mx["loss"],
                    "val_acc_gap_pp": 100 * (nv["accuracy"] - mx["accuracy"]),
                }
            )
    return {"times": times, "ratios": ratios, "preparation": probes}


if __name__ == "__main__":
    save(ROOT, report())
