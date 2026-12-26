"""Validate trained E32 prefill controls, cold selection, reload and all replay pairs."""

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import median

from . import compare_frozen_banks as study
from .report_nvfp4_tail import write
from .report_trained_moe_prefill import TOKENS, measurement, paired


def timings(record, shard):
    expected = set(product(TOKENS, study.MODES[1:]))
    actual = record["timings"]
    if (
        len(actual) != len(expected)
        or {(r["tokens"], r["other"]) for r in actual} != expected
        or record["orders"] != list(study.t.prof.ORDERS)
        or record["replays"] != 16
    ):
        raise ValueError("Incomplete inference comparison")
    rows = [paired(row, bool(shard)) for row in actual]
    if rows != record["paired"]:
        raise ValueError("Paired statistics changed")
    return [{"gpu": shard, **r} for r in rows]


def shared_trials(journal, rec, old):
    """Require exactly the new shared plans on top of the original cache."""
    name = "frozen_situ/observations.jsonl"
    hashes = rec["observations"].copy()
    original = old["observations"].copy()
    variants = [asdict(p) for p in study._plans(True, 768)]
    size = len(TOKENS) * len(variants)
    lines = journal.splitlines(keepends=True)
    if (
        len(lines) <= size
        or sha256(journal).hexdigest() != hashes.pop(name)
        or sha256(b"".join(lines[:-size])).hexdigest() != original.pop(name)
        or hashes != original
    ):
        raise ValueError("Original trials changed or unexpected new trials")
    observed = list(map(json.loads, lines[-size:]))
    plans = rec["modes"]["separate"]["plans"]
    result = []
    if len(plans) != 6:
        raise ValueError("Wrong layer count")
    for n in TOKENS:
        found = [r for r in observed if r["features"]["context.workload.shape[0]"] == n]
        if len(found) != len(variants) or len({r["context_id"] for r in found}) != 1:
            raise ValueError("Incomplete SiTU search")
        selected = plans[0]["shared"][str(n)]
        if selected not in variants or any(
            p["shared"][str(n)] != selected for p in plans
        ):
            raise ValueError("Inconsistent shared plans")
        for cfg in variants:
            (trial,) = (r for r in found if r["config"] == cfg)
            out = trial["outcome"]
            ok = out["status"] == "ok"
            if (
                trial["family"] != "frozen_eden_situ"
                or any(
                    trial["features"][f"context.workload.shape[{i}]"] != 768
                    for i in (1, 2, 3)
                )
                or (cfg == selected and not ok)
                or (
                    ok
                    and (
                        out["max_abs_error"] != 0
                        or not out["timings_ms"]
                        or not all(isfinite(t) and t > 0 for t in out["timings_ms"])
                        or median(out["timings_ms"]) != out["median_ms"]
                    )
                )
            ):
                raise ValueError("Invalid shared trial")
            result.append(
                {
                    "gpu": rec["shard"],
                    "tokens": n,
                    **cfg,
                    "selected": cfg == selected,
                    "status": out["status"],
                    "compile_ms": out["compile_ms"],
                    "median_us": 1000 * out["median_ms"] if ok else None,
                }
            )
    return result


def audit(root, shard):
    path = root / "setup.json"
    setup = json.loads(path.read_text())
    rec = measurement(root / "timing.json", "banks", shard, study.source())
    old = measurement(
        study.t.DEST / f"prefill{shard}.json", "prefill", shard, study.t.source()
    )
    if (
        rec["reload_of"] != sha256(path.read_bytes()).hexdigest()
        or rec["meta"] != old["meta"]
        or rec["shard"] != shard
        or rec["policy"] != json.loads(json.dumps(asdict(study.t.exp.POLICY)))
        or any(
            setup[k] != rec[k]
            for k in (
                "observations",
                "policy",
                "router",
                "meta",
                "shard",
                "source",
                "torch",
            )
        )
        or not rec["observations"]
        or study.reuse_keys(rec["modes"]) != study.reuse_keys(setup["modes"])
        or rec["router"]["config"]["quota_threshold"] != 512
        or not rec["router"]["config"]["segmented_quotas"]
    ):
        raise ValueError("Changed checkpoint, plans, routing policy or tuning journals")
    startup = []
    scores = []
    for mode in study.MODES:
        ref = "nv" if mode in ("fixed", "separate") else mode
        for j, shape in enumerate(study.t.setup.SHAPES):
            n = shape[0] * shape[1]
            cap = rec["captures"][str(n)][mode]
            control = old["captures"][str(n)][ref]
            if (
                cap["hash"] != control["hash"]
                or tuple(cap["shape"]) != shape
                or cap.get("compiled_quality") != control.get("compiled_quality")
            ):
                raise ValueError("Compiled readout changed")
            if n == 8192:
                score = cap["compiled_quality"]
                scores.append(
                    {
                        "gpu": shard,
                        "mode": mode,
                        "loss": score["loss"],
                        "accuracy": score["accuracy"],
                        "model_bytes": rec["modes"][mode]["bytes"],
                    }
                )
            for phase, doc in (("setup", setup), ("reload", rec)):
                model = doc["modes"][mode]
                call = model["calls"][j]
                if (
                    call["hash"] != old["modes"][ref]["calls"][j]["hash"]
                    or tuple(call["shape"]) != shape
                    or model["bytes"] != old["modes"][ref]["bytes"]
                    or not all(
                        isfinite(t) and t > 0
                        for t in (
                            call["first_s"],
                            call["warm_s"],
                            model["prepare_s"],
                            cap["compile_s"],
                        )
                    )
                ):
                    raise ValueError("Invalid setup or changed eager output")
                startup.append(
                    {
                        "gpu": shard,
                        "phase": phase,
                        "mode": mode,
                        "tokens": n,
                        "prepare_s": model["prepare_s"],
                        "first_s": call["first_s"],
                        "warm_s": call["warm_s"],
                        "compile_s": cap["compile_s"] if phase == "reload" else None,
                    }
                )
    path = root / "cache" / "frozen_situ" / "observations.jsonl"
    if not path.exists():
        path = root / "observations.jsonl"
    return (
        timings(rec, shard),
        scores,
        startup,
        shared_trials(path.read_bytes(), rec, old),
    )


def startup_reuse(record, setup, shard):
    """Check the primer, arm order and actual per-layer compiler calls."""
    if (record["shard"], setup["shard"], record["meta"]) != (
        shard,
        shard,
        setup["meta"],
    ):
        raise ValueError("Changed startup control")
    arms = [False, bool(shard), not shard, not shard, bool(shard)]
    rows = []
    for (trial, n), sample in zip(
        product(range(5), reversed(TOKENS)), record["samples"], strict=True
    ):
        reuse = arms[trial]
        calls = sample["calls"]
        if (
            (sample["trial"], sample["tokens"], sample["reuse"]) != (trial, n, reuse)
            or [name for name, _ in calls]
            != ["initialize", "body", "body"] * (1 if reuse else 6)
            or sum(t for _, t in calls) != sample["compile_s"]
            or sample["compile_s"] > sample["first_s"]
            or not all(
                isfinite(t) and t > 0
                for t in [sample["first_s"], sample["warm_s"], *(t for _, t in calls)]
            )
        ):
            raise ValueError("Invalid routing compiler observation")
        if trial:
            rows.append(dict(gpu=shard, **sample, count=len(calls)))
            del rows[-1]["calls"]
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Parent of run0 and run1")
    p.add_argument("--shards", type=int, choices=(0, 1), nargs="+", default=[0, 1])
    a = p.parse_args()
    if len(a.shards) != len(set(a.shards)):
        p.error("Repeated GPU")
    rows = [audit(a.root / f"run{i}", i) for i in a.shards]
    for name, data in zip(
        ("timings", "scores", "startup", "trials"), zip(*rows, strict=True), strict=True
    ):
        write(a.root / f"{name}.csv", [item for group in data for item in group])
    reuse = []
    for i in a.shards:
        path = a.root / f"run{i}"
        if (path / "start.json").exists():
            reuse.extend(
                startup_reuse(
                    json.loads((path / "start.json").read_text()),
                    json.loads((path / "setup.json").read_text()),
                    i,
                )
            )
    if reuse:
        write(a.root / "reuse.csv", reuse)


if __name__ == "__main__":
    main()
