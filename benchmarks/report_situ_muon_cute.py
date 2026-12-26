"""Audit CuTe Muon trajectories and summarize paired routed-layer timings."""

import argparse
import math
from pathlib import Path
from statistics import median

from benchmarks.archive_sources import same_sources

from . import compare_situ_muon_rms as bench
from . import report_situ_muon_exact as prior
from .report_nvfp4_tail import write
from .score_nvfp4_goal import quantile

ROOT = bench.study.ROOT
load = prior.load
ORDERS = ("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")


def training(root, t, verify_data):
    path = root / str(t)
    src = prior.ROOT / str(t)
    base = bench.exact.parent.ROOT / str(t)
    meta = load(path / "setup.json")
    old = load(src / "setup.json")
    original = load(base / "setup.json")
    list(prior.cross.parent.validate(load(base / "cold.json"), original, t))
    prior.setup(old, original, load(base / "731.json"), t)
    assert same_sources(
        meta["sources"],
        bench.study.sources(5 if t == 4096 else 0),
        "8778e64e93e6b235d7305ec5abba8713ce9aa3f75f104ff17b8538ea84dff9e9",
        "cea92981bd81f958ab68175218c55bf2540759e3254a4ac7383681446ec9324a",
    )
    for field in ("tokens", "device", "torch", "plans"):
        assert meta[field] == old[field]
    for seed in bench.adam.SEEDS:
        name = f"{seed}.json"
        trial = load(path / name)
        ref = load(src / name)
        list(prior.scores(t, seed, ref, load(base / name), verify_data))
        assert trial == {k: ref[k] for k in ("seed", "hashes", *bench.exact.MODES)}
    return meta


def summarize(record, t, names):
    a, b = names
    meta = record["metadata"]
    assert meta["arms"] == {"A": a, "B": b} and meta["tokens"] == t
    assert record["clock"] == "cuda" and record["gap_s"] == 4 and record["repeats"] == 1
    assert record["warmup"] == bench.WARMUP and meta["steps"] == bench.STEPS
    samples = record["phase_ms"]
    assert "".join(k for k, _ in samples) == "".join(ORDERS)
    for _, values in samples:
        assert len(values) == 4 and all(0 < x < math.inf for x in values)
        assert abs(sum(values[:3]) - values[3]) < 1e-5
    for i, (g, order) in enumerate(zip(record["groups"], ORDERS, strict=True)):
        assert g["order"] == order and g["before"] and g["after"]
        for k in "AB":
            assert len(g[k]) == 4 and all(0 < x < math.inf for x in g[k])
            # The paired timer also contains transitions between successive
            # layers. The sum of the layer spans must fit inside it.
            nested = [
                v[-1] * bench.STEPS for a0, v in samples[8 * i : 8 * i + 8] if a0 == k
            ]
            assert all(x <= total + 1e-4 for x, total in zip(nested, g[k], strict=True))
    for j, phase in enumerate(bench.PHASES):
        pairs = [
            {k: [v[j] for arm, v in samples[i : i + 8] if k == arm] for k in "AB"}
            for i in range(0, 32, 8)
        ]
        across = {k: [v for g in pairs for v in g[k]] for k in "AB"}
        ratios = [median(g["B"]) / median(g["A"]) for g in pairs]
        ac, bc = (median(across[k]) for k in "AB")
        yield {
            "tokens": t,
            "a": a,
            "b": b,
            "phase": phase,
            "a_us": ac * 1000,
            "b_us": bc * 1000,
            "paired_speedup": 1 / median(ratios),
            "pooled_speedup": ac / bc,
            "change_pct": 100 * (median(ratios) - 1),
            "b_wins": sum(r < 1 for r in ratios),
            **{f"group_{i + 1}": 1 / r for i, r in enumerate(ratios)},
            **{
                f"{k.lower()}_p{q}_us": 1000 * quantile(across[k], q / 100)
                for k in "AB"
                for q in (95, 99)
            },
        }


def timings(row, meta):
    for key in ("sources", "torch", "device", "tokens", "plans"):
        assert row[key] == meta[key]
    assert row["driver"] == bench.adam.layer.writers.tuned.signature(
        Path(bench.__file__)
    )
    assert row["capability"] == [12, 0] and tuple(row["phases"]) == bench.PHASES
    verified = row["validated"]
    for d in verified.values():
        prior.cross.audit.digest(d)
    for k in ("mx", "nv"):
        assert verified[k + "_shape"] != verified[k + "_cute"] == verified[k + "_split"]
    assert verified["nv_staged"] == verified["nv_cute"]
    for record, names in zip(row["pairs"], bench.PAIRS, strict=True):
        yield from summarize(record, meta["tokens"], names)


def report(root, verify_data=False):
    results = []
    for t in (4096, 8192):
        meta = training(root, t, verify_data)
        results.extend(timings(load(root / f"timing{t}.json"), meta))
    write(root / "timings.csv", results)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=ROOT)
    p.add_argument("--verify-data", action="store_true")
    args = p.parse_args()
    for r in report(args.root, args.verify_data):
        if r["phase"] in ("joint", "optimizer") or (r["a"], r["b"]) == bench.PAIRS[-1]:
            print(
                r["tokens"],
                r["a"],
                r["b"],
                r["phase"],
                *[
                    round(r[k], 4)
                    for k in (
                        "a_us",
                        "b_us",
                        "paired_speedup",
                        "pooled_speedup",
                        "change_pct",
                        "b_wins",
                    )
                ],
            )
