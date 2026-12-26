"""Audit E128 trained checkpoint provenance, tuning reload, quality and pairs."""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from . import prefill_e128 as study
from .report_nvfp4_tail import write
from .snapshot_e128_prefill import STUDY, audit, signature
from .trained_moe_prefill import DEST as PREFILL

DEST = PREFILL / "e128"


def journal(cold, cache, opt):
    """Reduce only the trial logs covered by the cold snapshot."""
    if study.profile.ev.cache_signature(cache) != cold["observations"]:
        raise ValueError("Inference journal changed")
    groups = defaultdict(list)
    for path in cache.rglob("observations.jsonl"):
        for line in path.read_text().splitlines():
            d = json.loads(line)
            f = d["features"]
            n = int(f.get("context.workload.m") or f["context.workload.shape[0]"])
            groups[n, d["family"]].append(d)
    result = []
    for (n, family), records in sorted(groups.items()):
        good = [o for o in records if o["outcome"]["status"] == "ok"]
        assert good
        times = {
            r["config"]["enabled"]: r["outcome"]["median_ms"] * 1000
            for r in good
            if family == "frozen_situ_input"
        }
        result.append(
            {
                "optimizer": opt,
                "tokens": n,
                "family": family,
                "trials": len(records),
                "passed": len(good),
                "compile_ms": sum(d["outcome"]["compile_ms"] or 0 for d in records),
                "separate_us": times.get(False),
                "shared_us": times.get(True),
            }
        )
    return result


def check(root, i, opt):
    first = root / f"setup{i}.json"
    cold = json.loads(first.read_bytes())
    r = json.loads((root / f"timing{i}.json").read_bytes())
    log = STUDY / opt / "fp32_711.json"
    original = audit(log, opt, 711, "fp32")
    assert r["source"] == study.source()
    assert r["setup_hash"] == sha256(first.read_bytes()).hexdigest()
    for k in ("meta", "source", "observations", "policy", "router"):
        assert cold[k] == r[k]
    assert r["observations"] and r["meta"]["log"] == signature(log)
    for k, v in r["meta"].items():
        if k not in ("weights", "log"):
            assert original[k] == v
    assert len(r["meta"]["weights"]) == 64
    assert r["policy"] == json.loads(json.dumps(asdict(study.POLICY)))
    assert r["orders"] == list(study.profile.ORDERS) and r["replays"] == 16
    assert set(r["modes"]) == set(study.MODES)
    expected = set()
    scores = []
    for j, (b, t) in enumerate(study.SHAPES):
        n = b * t
        key = str(n)
        used = sum(p["reuse"][key] for p in r["modes"]["nv"]["plans"])
        caps = r["captures"][key]
        assert set(caps) == set(study.MODES) | ({"separate"} if used else set())
        if used:
            for field in ("hash", "accuracy", "loss"):
                assert caps["separate"][field] == caps["nv"][field]
        expected.update((n, m) for m in caps if m != "nv")
        for m in study.MODES:
            cur, base = r["modes"][m], cold["modes"][m]
            assert cur["plans"] == base["plans"] and cur["bytes"] == base["bytes"]
            c, d, cap = cur["calls"][j], base["calls"][j], caps[m]
            assert c["shape"] == d["shape"] == [b, t] and c["hash"] == d["hash"]
            assert (
                cap["targets"] == 1024 * t
                and 0 < cap["loss"] < 10
                and 0 <= cap["accuracy"] <= 1
            )
            assert 0 <= cap["eager_relative_l2"] < 0.4
            scores.append(
                dict(
                    optimizer=opt,
                    tokens=n,
                    mode=m,
                    reuse_layers=used if m == "nv" else 0,
                    bytes=cur["bytes"],
                    cold_prepare_s=base["prep_s"],
                    first_s=d["first_s"],
                    reload_prepare_s=cur["prep_s"],
                    reload_s=c["first_s"],
                    warm_s=c["warm_s"],
                    **{k: v for k, v in cap.items() if k != "hash"},
                )
            )
    times = [study.paired(row, bool(i)) for row in r["timings"]]
    assert r["paired"] == times and len(times) == len(expected)
    assert {(a["tokens"], a["other"]) for a in times} == expected
    return [dict(optimizer=opt, **a) for a in times], scores


def report(root, caches=None):
    times, scores, trials = [], [], []
    for i, opt in enumerate(("adamw", "muon")):
        t, s = check(root, i, opt)
        times.extend(t)
        scores.extend(s)
        if caches is not None:
            setup = json.loads((root / f"setup{i}.json").read_bytes())
            trials.extend(journal(setup, caches[i], opt))
    write(root / "latency.csv", times)
    write(root / "scores.csv", scores)
    if trials:
        write(root / "trials.csv", trials)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEST)
    p.add_argument("--caches", type=Path, nargs=2)
    args = p.parse_args()
    report(args.root, args.caches)
