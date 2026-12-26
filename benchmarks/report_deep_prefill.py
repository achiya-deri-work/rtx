"""Check checkpoint identity, solver policy, journals, paired latencies and validation."""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import median, quantiles

from .report_deep_e128 import OPTS, ROOT, read, verify, write
from .report_e32_stack import ORDERS

DEST = ROOT / "depth8" / "inference"
TOKENS = (512, 4096, 8192, 32768)
MODES = {"nv", "mx", "bf16"}


def pair(result, reverse):
    other = result["other"]
    data = result["samples"]
    assert len(data) == 32 and all(isfinite(v["us"]) and v["us"] > 0 for v in data)
    groups = []
    for i, order in enumerate(ORDERS):
        rows = data[i * 8 : i * 8 + 8]
        assert [r["group"] for r in rows] == [i] * 8
        assert [r["arm"] for r in rows] == [
            other if (s == "B") ^ reverse else "nv" for s in order
        ]
        groups.append(
            median(v["us"] for v in rows if v["arm"] == other)
            / median(v["us"] for v in rows if v["arm"] == "nv")
        )
    assert groups == result["groups"] and result["nv_speedup"] == median(groups)
    out = {
        "reference": other,
        "speedup": median(groups),
        "min": min(groups),
        "max": max(groups),
    }
    for arm, key in (("nv", "nv"), (other, "other")):
        samples = [d["us"] for d in data if d["arm"] == arm]
        qs = quantiles(samples, n=100, method="inclusive")
        stats = {
            "n": len(samples),
            "p50": median(samples),
            "p95": qs[94],
            "p99": qs[98],
        }
        assert result[key + "_us"] == stats and len(samples) == 16
        out.update({f"{key}_{q}_us": v for q, v in stats.items() if q != "n"})
    return out


def check(board, raw, doc):
    setup = json.loads(raw)
    opt = OPTS[board]
    path = ROOT / "depth8" / f"{opt}742.json"
    ref = read(path)
    verify(ref, opt, 742, read(ROOT / f"{opt}742.json"))
    assert doc["cold_hash"] == sha256(raw).hexdigest()
    assert doc["pid"] != setup["pid"] and doc["board"] == board
    assert setup["board"] == board
    for k in ("source", "meta", "policy", "observations", "winners"):
        assert doc[k] and doc[k] == setup[k]
    assert doc["policy"]["max_trials"] == 64 and doc["policy"]["max_seconds"] == 180
    assert len(bytes.fromhex(doc["source"])) == 32
    m = doc["meta"]
    assert m["log_sha256"] == sha256(path.read_bytes()).hexdigest()
    assert len(bytes.fromhex(m["weights"])) == 32
    assert {k: v for k, v in m.items() if k not in ("weights", "log_sha256")} == {
        k: ref[k]
        for k in (
            "init",
            "steps",
            "seed",
            "params",
            "device",
            "opt",
            "torch",
            "recipe",
            "data",
            "validation",
            "equal_data",
        )
    }
    assert doc["orders"] == list(ORDERS) and doc["gap"] == 4 and doc["replays"] == 16
    keys = set(map(str, TOKENS))
    assert set(doc["captures"]) == keys
    assert set(doc["modes"]) == set(setup["modes"]) == MODES
    costs = []
    for mode in sorted(MODES):
        cold, hot = setup["modes"][mode], doc["modes"][mode]
        for a in (cold, hot):
            assert set(a["calls"]) == keys and 0 < a["prep_s"] < float("inf")
            assert all(
                0 < v[t] < float("inf")
                for v in a["calls"].values()
                for t in ("first_s", "warm_s")
            )
        assert cold["plans"] == hot["plans"] and cold["bytes"] == hot["bytes"] > 0
        if mode != "bf16":
            assert len(hot["plans"]) == 8
            for layer in hot["plans"]:
                if mode == "mx":
                    assert set(layer) == keys
                else:
                    assert all(
                        set(layer[k]) == keys for k in ("shared", "routed", "reuse")
                    )
        for n in keys:
            assert cold["calls"][n]["hash"] == hot["calls"][n]["hash"]
            assert len(bytes.fromhex(hot["calls"][n]["hash"])) == 32
        costs.append(
            {
                "optimizer": opt,
                "precision": mode,
                "mib": hot["bytes"] / 2**20,
                "cold_pack": cold["prep_s"],
                "reload_pack": hot["prep_s"],
                "cold_first": sum(v["first_s"] for v in cold["calls"].values()),
                "reload_first": sum(v["first_s"] for v in hot["calls"].values()),
            }
        )
    for rec in doc["captures"].values():
        assert len(rec["inputs"]) == len(set(rec["inputs"])) == 16
        assert set(rec["scores"]) == MODES
        for s in rec["scores"].values():
            assert 0 < s["loss"] < float("inf") and 0 <= s["accuracy"] <= 1
            assert s["targets"] == ref["task"]["validation_targets"] == 78848
            assert 0 <= s["eager_relative_l2"] < 0.4 and 0 < s["compile_s"] < float(
                "inf"
            )
            assert len(bytes.fromhex(s["cycle"])) == 32
    rows = []
    remaining = {(n, m) for n in TOKENS for m in ("mx", "bf16")}
    for result in doc["timings"]:
        n, mode = result["tokens"], result["other"]
        assert (n, mode) in remaining
        remaining.remove((n, mode))
        scores = doc["captures"][str(n)]["scores"]
        nv, other = scores["nv"], scores[mode]
        rows.append(
            {
                "optimizer": opt,
                "batch": n // 512,
                "tokens": n,
                "pools": max(1, n // 8192),
                **pair(result, bool(board)),
                "nv_loss": nv["loss"],
                "ref_loss": other["loss"],
                "nv_accuracy": nv["accuracy"],
                "ref_accuracy": other["accuracy"],
                "loss_delta": nv["loss"] - other["loss"],
                "accuracy_pp": 100 * (nv["accuracy"] - other["accuracy"]),
            }
        )
    assert not remaining
    return sorted(rows, key=lambda r: (r["tokens"], r["reference"])), costs


def collect_trials(root, doc):
    """Reduce only the exact journals used before and after the process restart."""
    journals = {str(p.relative_to(root)): p for p in root.rglob("observations.jsonl")}
    assert journals.keys() == doc["observations"].keys()
    result = []
    for index, (name, path) in enumerate(sorted(journals.items())):
        raw = path.read_bytes()
        assert sha256(raw).hexdigest() == doc["observations"][name]
        for line in raw.splitlines():
            row = json.loads(line)
            f, o = row["features"], row["outcome"]
            n = int(f.get("context.workload.m") or f["context.workload.shape[0]"])
            result.append([index, row["family"], n, o["status"], o["compile_ms"]])
    return result


def summarize(trials, doc):
    assert {r[0] for r in trials} == set(range(len(doc["observations"])))
    groups = defaultdict(list)
    for name, family, n, status, ms in trials:
        assert n in TOKENS and ms is not None and 0 <= ms < float("inf")
        groups[n, family].append((status, ms))
    assert all(
        (n, family) in groups
        for n in TOKENS
        for family in (
            "frozen_eden_projection",
            "frozen_situ_experts",
            "frozen_eden_situ",
            "study_mx_e128",
            "mxfp8_weight_prequant_fwd",
        )
    )
    for (n, family), values in sorted(groups.items()):
        passed = sum(state == "ok" for state, _ in values)
        assert passed > 0
        yield {
            "optimizer": doc["meta"]["opt"],
            "tokens": n,
            "family": family,
            "proposed": len(values),
            "passed": passed,
            "compile_s": sum(ms for _, ms in values) / 1000,
        }


def check_stages(board, doc, isolated, private, shared):
    assert isolated["board"] == board and isolated["device"] == doc["meta"]["device"]
    assert isolated["torch"] == doc["meta"]["torch"]
    assert len(isolated["rows"]) == 8
    for b in (1, 64):
        rows = [r for r in isolated["rows"] if r["batch"] == b]
        assert [r["shared"] for r in rows] == [
            v ^ bool(board) for v in (False, True, True, False)
        ]
        assert len({r["digest"] for r in rows}) == 1
        assert len(bytes.fromhex(rows[0]["digest"])) == 32
        for r in rows:
            assert r["builds"] == (3 if r["shared"] else 24)
            assert 0 < r["next_seven_s"] < r["total_s"] < float("inf")
            assert r["total_s"] == r["first_s"] + r["next_seven_s"]
    assert private["source"] == shared["source"]
    assert len({r["pid"] for r in (private, shared, doc)}) == 3
    for key, variant in (("private", private), ("shared", shared)):
        assert variant["solver"] == key and variant["original_source"] == doc["source"]
        assert all(
            variant[k] == doc[k]
            for k in ("board", "policy", "meta", "observations", "winners", "cold_hash")
        )
        assert set(variant["modes"]) == MODES
        for mode, r in variant["modes"].items():
            ref = doc["modes"][mode]
            assert r["plans"] == ref["plans"] and r["bytes"] == ref["bytes"]
            assert set(r["calls"]) == set(ref["calls"])
            for n, v in r["calls"].items():
                assert v["hash"] == ref["calls"][n]["hash"]
                assert 0 < v["first_s"] < float("inf")
    for mode in sorted(MODES):
        old, new = [
            sum(r["first_s"] for r in arm["modes"][mode]["calls"].values())
            for arm in (private, shared)
        ]
        yield {
            "optimizer": doc["meta"]["opt"],
            "precision": mode,
            "private_s": old,
            "shared_s": new,
            "saved_s": old - new,
        }


def report(root=DEST, inputs=None):
    rows, costs, trial_rows = [], [], []
    directory = inputs or root
    archives = {}
    stage_rows = []
    for board in range(2):
        start = f"setup{board}.json"
        end = f"timing{board}.json"
        for filename in (start, end):
            archives[filename] = (directory / filename).read_bytes()
        doc = json.loads(archives[end])
        current, c = check(board, archives[start], doc)
        if board == 0:
            first = doc
        else:
            assert first["source"] == doc["source"]
            assert first["meta"]["weights"] != doc["meta"]["weights"]
            for n, case in first["captures"].items():
                assert case["inputs"] == doc["captures"][n]["inputs"]
        trial_file = f"trials{board}.json"
        if inputs:
            trials = collect_trials(inputs / f"cache{board}", doc)
            archives[trial_file] = (
                json.dumps(trials, separators=(",", ":"), allow_nan=False) + "\n"
            ).encode()
        else:
            trials = read(directory / trial_file)
        trial_rows.extend(summarize(trials, doc))
        stages = []
        for tag in ("stages", "private", "shared"):
            name = f"{tag}{board}.json"
            archives[name] = (directory / name).read_bytes()
            stages.append(json.loads(archives[name]))
        stage_rows.extend(check_stages(board, doc, *stages))
        rows.extend(current)
        costs.extend(c)
    if inputs:
        root.mkdir(parents=True, exist_ok=True)
        for name, data in archives.items():
            (root / name).write_bytes(data)
    write(root / "paired.csv", rows)
    write(root / "setup.csv", costs)
    write(root / "stages.csv", stage_rows)
    write(root / "trials.csv", trial_rows)
    return rows, costs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path)
    a = p.parse_args()
    report(inputs=a.inputs)
