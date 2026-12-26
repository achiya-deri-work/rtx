"""Audit the additional first-hit trials and trained E128 sharing comparison."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from .report_inline_prefill import DEST, SIZES, ratio, read, write


def extract(root, i, old, new):
    name = "frozen_situ/observations.jsonl"
    trials = []
    prior = read(root / f"timing{i}.json")
    here = read(root / f"joint_cold{i}.json")
    before, after = ((p / name).read_bytes() for p in (old, new))
    assert sha256(before).hexdigest() == prior["observations"][name]
    assert sha256(after).hexdigest() == here["observations"][name]
    assert after.startswith(before)
    for line in after[len(before) :].splitlines():
        raw = json.loads(line)
        assert raw["family"] == "frozen_situ_input"
        o = raw["outcome"]
        trials.append(
            {
                "tokens": int(raw["features"]["context.workload.shape[0]"]),
                "enabled": raw["config"]["enabled"],
                "copies": o["metadata"]["captured_steps_per_replay"],
                **{
                    k: o[k]
                    for k in (
                        "compile_ms",
                        "max_abs_error",
                        "status",
                        "timings_ms",
                        "median_ms",
                    )
                },
            }
        )
    (root / f"joint_trials{i}.json").write_text(
        json.dumps(trials, indent=2, allow_nan=False)
    )


def audit(root, i):
    prior = read(root / f"timing{i}.json")
    cold, hot, trials = (
        read(root / f"joint_{name}{i}.json") for name in ("cold", "timing", "trials")
    )
    for k in ("meta", "origin", "source", "observations", "orders", "replays", "gap"):
        assert cold[k] == hot[k]
    assert prior["source"] == hot["origin"] and prior["meta"] == hot["meta"]
    assert prior["orders"] == hot["orders"] and hot["replays"] == 16 and hot["gap"] == 4
    assert len(hot["telemetry"]) == 2
    assert len(trials) == 15 and len(hot["timings"]) == 36
    nv = prior["modes"]["nv"]
    assert cold["selected"]["plans"] == hot["selected"]["plans"]
    assert cold["selected"]["bytes"] == hot["selected"]["bytes"] == nv["bytes"]
    summary = []
    for n in SIZES:
        k = str(n)
        plans = hot["selected"]["plans"]
        assert len(plans) == 4
        for p, q in zip(plans, nv["plans"], strict=True):
            assert p["routed"] == q["routed"] and p["shared"] == q["shared"]
            assert p["reuse"][k] == plans[0]["reuse"][k] and q["reuse"][k] is False
        for part in (cold, hot):
            assert part["selected"]["calls"][k]["hash"] == nv["calls"][k]["hash"]
        for fld in ("hash", "loss", "accuracy", "targets", "equal_batches"):
            expected = prior["captures"][k]
            if fld != "equal_batches":
                expected = expected["nv"]
            assert hot["scores"][k][fld] == expected[fld]
        group = [t for t in trials if t["tokens"] == n]
        assert {t["enabled"] for t in group} == {True, False, "scan1", "pack1", "pack2"}
        assert all(
            t["status"] == "ok"
            and t["max_abs_error"] == 0
            and t["copies"] == 4
            and min(t["timings_ms"]) > 0
            for t in group
        )
        for arm in ("separate", "prior", "mx"):
            keys = {f"{n}-{b}" for b in range(4)}
            rows = [
                r for r in hot["timings"] if r["tokens"] in keys and r["other"] == arm
            ]
            assert len(rows) == 4 and {r["tokens"] for r in rows} == keys
            summary.append(
                {
                    "optimizer": hot["meta"]["opt"],
                    "tokens": n,
                    "control": arm,
                    "sharing": plans[0]["reuse"][k],
                    **ratio(rows, bool(i)),
                }
            )
    return summary


def report(root, out):
    write(out / "joint.csv", audit(root, 0) + audit(root, 1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEST)
    p.add_argument("--old", type=Path, nargs=2)
    p.add_argument("--new", type=Path, nargs=2)
    a = p.parse_args()
    if a.old or a.new:
        assert a.old and a.new
        for i in (0, 1):
            extract(a.root, i, a.old[i], a.new[i])
    report(a.root, a.root)
