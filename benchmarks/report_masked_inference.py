"""Check E32 and E128 checkpoint provenance, full-model replays and quality on hidden bytes."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from .report_e32_masked import OPTS, write
from .report_masked_stabilization import CONTROL
from .report_qualified_prefill import read
from .report_trained_moe_prefill import paired

ROOT = CONTROL.parent / "inference"


def quota(root, i):
    filename = root / f"maskedqual{i}.timed.json"
    base = json.loads(filename.read_bytes())
    result = json.loads((root / f"shortquota{i}.json").read_text())
    assert result["timed_hash"] == sha256(filename.read_bytes()).hexdigest()
    for k in ("meta", "board", "orders", "gap", "replays"):
        assert result[k] == base[k]
    cfg = result["configs"]
    a = cfg["direct"]["config"]
    b = cfg["segmented"]["config"]
    assert a["quota_threshold"] == 1024 and a["segmented_quotas"]
    assert {**a, "quota_threshold": 512} == b
    ref = base["captures"]["128"]
    for mode in ("mx", "nv", "bf16"):
        direct = result["checks"]["direct_" + mode]
        seg = result["checks"]["segmented_" + mode]
        assert direct["inputs"] == seg["inputs"] == ref["inputs"]
        assert (
            direct["all_logits"] == seg["all_logits"] and len(seg["all_logits"]) == 64
        )
        for k in ("cycle", "loss", "accuracy", "targets"):
            assert direct[k] == seg[k] == ref["scores"][mode][k]
    expected = {
        ("nv", "direct"),
        ("mx", "direct"),
        ("bf16", "direct"),
        (128, "bf16"),
        (128, "mx"),
    }
    rows = []
    for trial in result["timings"]:
        row = paired(trial, bool(i))
        key, other = row["tokens"], row["other"]
        expected.remove((key, other))
        rows.append(
            {
                "optimizer": OPTS[i],
                "trial": "segmented_" + (key if other == "direct" else "nv"),
                "reference": "direct_" + key
                if other == "direct"
                else "segmented_" + other,
                "speed": row["speed"],
                "min": row["min"],
                "max": row["max"],
                **{
                    label + "_us_" + q: row[arm + "_" + q]
                    for arm, label in (("nv", "trial"), ("other", "ref"))
                    for q in ("p50", "p95", "p99")
                },
            }
        )
    assert not expected
    return rows


def verify_e128(base, timed, tokens):
    from .report_masked_e128 import verify

    verify(base, base["opt"], 741)
    meta = timed["meta"]
    assert meta["native"] == base["start_scores"]["B"]
    assert meta["endpoints"] == [
        [r["step"], r["native"], r.get("common")]
        for r in base["rows"]
        if r["arm"] == "B"
    ]
    assert len(bytes.fromhex(meta["weights"])) == 32
    assert meta["recipe"] == base["recipe"]
    router = meta["router"]
    assert router["autotune"] == "off"
    c = router["config"]
    assert c["quota_threshold"] == 512 and c["segmented_quotas"]
    assert c["qb_backend"] == "native_warp_fused" and c["packed_row_backend"] == "warp"
    keys = set(map(str, tokens))
    assert set(timed["captures"]) == keys
    for n in keys:
        scores = timed["captures"][n]["scores"]
        assert set(scores) == {"nv", "mx", "bf16"}
        assert all(0 <= s["eager_relative_l2"] < 0.4 for s in scores.values())
    for mode in timed["modes"].values():
        assert mode["bytes"] > 0 and set(mode["calls"]) == keys
    for mode in ("mx", "nv"):
        plans = timed["modes"][mode]["plans"]
        assert len(plans) == 4
        for layer in plans:
            if mode == "nv":
                assert all(set(layer[k]) == keys for k in ("routed", "shared", "reuse"))
            else:
                assert set(layer) == keys


def report(root, boards=(0, 1), *, e128=False):
    results = []
    inputs = {}
    for i in boards:
        opt = OPTS[i]
        name = f"maskedqual{i}"
        if e128:
            from .report_masked_e128 import ROOT as e128_root

            raw = (e128_root / f"{opt}741.json").read_bytes()
            tokens = (128, 512, 4096, 8192, 32768)
        else:
            raw = (CONTROL / f"mlm741{opt}{i}.json").read_bytes()
            tokens = (128, 512, 4096, 8192)
        base = json.loads(raw)
        cold = json.loads((root / f"{name}.cold.json").read_text())
        timed = json.loads((root / f"{name}.timed.json").read_text())
        if e128:
            verify_e128(base, timed, tokens)
            assert all(
                set(mode["calls"]) == set(timed["captures"])
                for mode in cold["modes"].values()
            )
        assert timed["board"] == i
        assert timed["meta"]["log_sha256"] == sha256(raw).hexdigest()
        assert all(
            timed["meta"][k] == base[k]
            for k in (
                "steps",
                "opt",
                "init",
                "device",
                "torch",
                "recipe" if e128 else "router",
                "data",
                "validation",
                "seed",
                "params",
            )
        )
        assert timed["replays"] == 16 and timed["gap"] == 4
        assert timed["orders"] == ["ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB"]
        assert timed["winners"] and timed["observations"]
        assert set(timed["modes"]) == {"nv", "mx", "bf16"}
        for row in read(root, name, tokens=tokens):
            n = str(row["tokens"])
            capture = timed["captures"][n]
            assert len(capture["inputs"]) == 16
            assert inputs.setdefault(n, capture["inputs"]) == capture["inputs"]
            scores = capture["scores"]
            assert all(
                len(v["cycle"]) == 64
                and 0 <= v["accuracy"] <= 1
                and 0 < v["loss"] < float("inf")
                for v in scores.values()
            )
            # Counts from the fixed validation masks, including only the
            # first 128 positions of each sample in the shortest case.
            prefix, full = (19667, 78848) if e128 else (4892, 19712)
            assert row["targets"] == (prefix if row["tokens"] == 128 else full)
            other = row["other"]
            result = {
                "optimizer": opt,
                "tokens": row["tokens"],
                "reference": other,
                "speed": row["speed"],
                "low": row["min"],
                "high": row["max"],
                "targets": row["targets"],
                "loss_change": row["loss_delta"],
                "accuracy_change_pp": row["accuracy_pp"],
            }
            for mode, label in (("nv", "nv"), (other, "ref")):
                measure = timed["modes"][mode]
                result.update(
                    {
                        label + "_" + key: scores[mode][key]
                        for key in ("loss", "accuracy", "eager_relative_l2")
                    }
                )
                result.update(
                    {
                        label + "_us_" + q: row[
                            ("nv" if mode == "nv" else "other") + "_" + q
                        ]
                        for q in ("p50", "p95", "p99")
                    }
                )
                result[label + "_mib"] = measure["bytes"] / 2**20
                result[label + "_cold_s"] = cold["modes"][mode]["calls"][n]["first_s"]
                result[label + "_reload_s"] = measure["calls"][n]["first_s"]
            results.append(result)
            print(
                opt,
                n,
                other,
                *[
                    round(result[col], 5)
                    for col in ("speed", "loss_change", "accuracy_change_pp")
                ],
            )
    write(root / "paired.csv", results)
    if any((root / f"shortquota{i}.json").exists() for i in boards):
        write(root / "quota.csv", [r for i in boards for r in quota(root, i)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?")
    p.add_argument("--e128", action="store_true")
    p.add_argument("--boards", nargs="+", type=int, choices=(0, 1), default=(0, 1))
    a = p.parse_args()
    if a.root is None:
        a.root = Path("docs/nvfp4_goal/masked_e128/inference") if a.e128 else ROOT
    report(**vars(a))
