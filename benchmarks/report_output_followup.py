"""Audit the matched Muon replays and AdamW held-out confirmations separately."""

import argparse
import json
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import mean, median

from . import report_output_columns as cols

parent = cols.parent
ROOT = cols.ROOT
SEEDS = (881, 882, 883)
SHORT = ("mx", "s16", "q0g0", "q1g0", "q2g3", "q4g8")
FULL = ("mx", "s16", "early")


def timing(d, keys):
    assert len(d["rows"]) == 16 * len(keys)
    reverse = bool((d["seed"] + int(d["opt"] == "muon")) % 2)
    n = 4 * len(keys)
    for g in range(4):
        rows = d["rows"][n * g : n * (g + 1)]
        assert [r["key"] for r in rows] == parent.order(keys, g, reverse)
        for k in keys:
            subset = [r for r in rows if r["key"] == k]
            steps = [
                [49, 86, 123, 160],
                [272, 384, 496, 607],
                [719, 831, 943, 1054],
                [1166, 1278, 1389, 1500],
            ]
            expected = steps[g if keys == FULL else 0]
            assert [r["step"] for r in subset] == expected
            previous = expected[0] - (37 if expected[0] == 49 else 112)
            for r in subset:
                assert r["group"] == g and r["count"] == r["step"] - previous
                previous = r["step"]
                assert len(r["phase_ms"]) == 3 and all(
                    isfinite(t) and t > 0
                    for t in (r["wall_ms"], r["gpu_ms"], *r["phase_ms"])
                )
    for k in keys:
        # The parent report uses "long" for the shared prefix of two arms.
        # Here there is only one intervention, so use its own first four samples.
        data = d
        if k == "early":
            data = dict(
                d,
                rows=[
                    dict(r, key="long")
                    if r["key"] == "early" and r["group"] == 0
                    else r
                    for r in d["rows"]
                ],
            )
        for r in parent.grouped(data, k):
            yield {
                **r,
                "shared": 0,
                "pass": int(min(r["wall_ms_vs_mx"], r["gpu_ms_vs_mx"]) >= 1.25),
            }


def audit_replay(d, seed, search):
    assert d["seed"] == seed and d["opt"] == "muon"
    assert all(d[k] == search[k] for k in ("device", "torch"))
    old = (parent.ROOT / "follow" / f"muon{seed}.json").read_bytes()
    assert d["control"] == sha256(old).hexdigest()
    previous = json.loads(old)
    base, _, _ = parent.load_screen(parent.ROOT, "muon", seed)
    assert d["plans"] == {k: search["configs"][k] for k in SHORT[2:]}
    for key in SHORT:
        expected = (
            base["history"][key]
            if key in ("mx", "s16")
            else previous["history"]["long"]
        )
        assert (
            d["history"][key] == sha256(json.dumps(expected[:160]).encode()).hexdigest()
        )
    return list(timing(d, SHORT))


def audit_confirmation(d, seed, base):
    assert d["opt"] == "adamw" and d["seed"] == seed and d["mode"] == "dx_first"
    for k in ("device", "torch", "plans"):
        assert d[k] == base[k]
    assert d["task"] == {**base["task"], "mask_seed": seed + 8000}
    extra = d["extra"]
    assert extra["targets"] == 315392 and extra["seed"] == 23881
    assert 1500 * 8192 <= extra["start"] and extra["stop"] <= base["extra"]["start"]
    assert extra["stop"] - extra["start"] == 256 * 8192
    assert d["handoff"] > 0 and d["gc"] > 0
    assert d["history"].keys() == d["final"].keys() == set(FULL)
    a, b = d["history"]["early"], d["history"]["s16"]
    assert a[:12] == b[:12] and a[12][:2] == b[12][:2] and a[12][2] != b[12][2]
    assert d["final"]["early"]["rng"] == d["final"]["s16"]["rng"]
    assert d["final"]["mx"]["native"] == d["final"]["mx"]["common"]
    assert [r["step"] for r in d["checks"]] == [160, 607, 1054, 1500]
    for r in d["checks"]:
        parent.finite([r["scores"][k] for k in FULL], 3)
    for k in FULL:
        parent.finite(d["history"][k], 1500, 3)
        parent.finite([d["final"][k][v] for v in ("native", "common")], 2)
    return list(timing(d, FULL))


def summarize(groups, keys):
    for k in keys:
        rows = [r for r in groups if r["arm"] == k]
        assert len(rows) == 12
        yield {
            "optimizer": rows[0]["optimizer"],
            "arm": k,
            "wall": parent.ratio([r["wall_ms_vs_mx"] for r in rows]),
            "gpu": parent.ratio([r["gpu_ms_vs_mx"] for r in rows]),
            "min": min(min(r["wall_ms_vs_mx"], r["gpu_ms_vs_mx"]) for r in rows),
            "pass": sum(r["pass"] for r in rows),
            "backward_ms": median(r["backward"] for r in rows),
        }


def report(root=ROOT, out=ROOT):
    search = json.loads((root / "search.json").read_bytes())
    assert len(search["us"]) == 99
    ranks = []
    for name, t in search["us"].items():
        assert len(t) == 5 and all(isfinite(x) and x > 0 for x in t)
        ranks.append(
            {"config": name, "median_us": median(t), "min_us": min(t), "max_us": max(t)}
        )
    ranks.sort(key=lambda r: r["median_us"])
    for row in ranks:
        row["replayed"] = int(row["config"] in {k + "_dx_first" for k in SHORT[2:]})
    repeated = []
    locked = []
    seeds = []
    manifests = []
    for seed in parent.ref.SEEDS:
        d = json.loads((root / "recheck" / f"muon{seed}.json").read_bytes())
        repeated.extend(audit_replay(d, seed, search))
        manifests.append(d["source"])
    assert all(m == manifests[0] for m in manifests)
    base, _, _ = parent.load_screen(parent.ROOT, "adamw", 751)
    docs = [
        json.loads((root / "confirm" / f"adamw{s}.json").read_bytes()) for s in SEEDS
    ]
    for d, seed in zip(docs, SEEDS, strict=True):
        locked.extend(audit_confirmation(d, seed, base))
        assert d["source"] == docs[0]["source"] and d["extra"] == docs[0]["extra"]
        for k in FULL:
            r = parent.per_seed(d, k)
            r["handoff_ms"] = 1000 * d["handoff"] if k == "early" else 0
            r["wall_including_handoff"] = sum(
                x["count"] * x["wall_ms"] for x in d["rows"] if x["key"] == "mx"
            ) / (r["wall_ms_sum"] + r["handoff_ms"])
            seeds.append(r)
    for field in ("init", "data"):
        assert len({d[field] for d in docs}) == 3
    summary = list(summarize(locked, FULL))
    for r in summary:
        sub = [s for s in seeds if s["arm"] == r["arm"]]
        for key in ("native_loss", "native_accuracy", "common_loss", "common_accuracy"):
            r[key] = mean(s[key] for s in sub)
        r["total_wall_with_handoff"] = median(s["wall_including_handoff"] for s in sub)
    for path, rows in (
        ("search", ranks),
        ("replay_groups", repeated),
        ("replay", list(summarize(repeated, SHORT))),
        ("fresh_groups", locked),
        ("fresh_seeds", seeds),
        ("fresh", summary),
    ):
        parent.write(out / (path + ".csv"), rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=ROOT)
    a = p.parse_args()
    report(a.root, a.root)
