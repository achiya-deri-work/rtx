"""Audit H128 32K trajectories, data order, matched GPU time and quality bounds."""

import argparse
import hashlib
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from statistics import stdev

import numpy as np

from . import report_situ_h128_learning as learning
from .report_situ_h128_dx import ROOT as SCHEDULES
from .report_situ_h128_dx import load, verify
from .score_nvfp4_goal import quantile

ROOT = SCHEDULES / "learning"
CORPUS = Path("training_data/tinystories-train-00000.byte_tokens.npy")
BATCH = 64
LIMIT = 4500


@lru_cache(maxsize=3)
def order(seed):
    rng = np.random.Generator(np.random.PCG64(seed))

    def part(a, b):
        values = np.arange(a * BATCH, b * BATCH, dtype=np.int64)
        return values if seed == 711 else rng.permutation(values)

    return np.concatenate((part(0, learning.END), part(learning.END, LIMIT)))


@lru_cache(maxsize=64)
def stream_hash(corpus, seed, steps):
    data = np.load(corpus, mmap_mode="r")
    size = BATCH * 513
    assert data.ndim == 1 and len(data) >= (LIMIT + 16) * size
    if steps == 0:
        return hashlib.sha256(data[-16 * size :].astype(np.int64)).hexdigest()
    assert 0 < steps <= LIMIT
    windows = data[: LIMIT * size].reshape(-1, 513)
    indices = order(seed)[: steps * BATCH]
    h = hashlib.sha256()
    for i in range(0, len(indices), 4096):
        h.update(windows[indices[i : i + 4096]].astype(np.int64))
    return h.hexdigest()


def audit(d, root, e, opt, seed, key, corpus=None):
    source = root.parent / f"hdxorder{e}.json"
    ref = load(source)
    verify(
        ref,
        load(root.parent.parent / "prenorm" / f"hpr{e}head.json"),
        load(root.parent / f"hdx{e}.json"),
        cast=True,
        stripe=True,
    )
    assert d["reference"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert d["permutation"] == hashlib.sha256(order(seed)).hexdigest()
    for k in ("device", "torch", "params", "validation", "tokens"):
        assert d[k] == ref[k], k
    if corpus:
        for k, n in [
            ("data", learning.END),
            ("validation", 0),
            ("consumed", d["step"]),
        ]:
            assert d[k] == stream_hash(corpus, seed, n), k
    return learning.audit(d, e, opt, seed, key, study=root, pool=ref)


def crossing(points, view):
    """First recorded NV match to both MX endpoint metrics that holds thereafter."""
    target = next(
        row
        for row in points
        if row["basis"] == "data" and row["mx_step"] == learning.END
    )
    loss = target[f"{view}_loss_mx"]
    accuracy = target[f"{view}_accuracy_mx"]
    first = previous = None
    count = 0
    for row in sorted(points, key=lambda p: p["nv_step"], reverse=True):
        if row[f"{view}_loss_nv"] > loss or row[f"{view}_accuracy_nv"] < accuracy:
            previous = row
            break
        if first is None or row["nv_step"] != first["nv_step"]:
            count += 1
        first = row
    return {
        **{k: target[k] for k in ("experts", "opt", "seed")},
        "view": view,
        "target_loss": loss,
        "target_accuracy": accuracy,
        "mx_s": target["mx_ms"] / 1000,
        "last_miss_step": previous["nv_step"] if previous else None,
        "last_miss_s": previous["nv_ms"] / 1000 if previous else None,
        "nv_step": first["nv_step"] if first else None,
        "nv_s": first["nv_ms"] / 1000 if first else None,
        "saved_pct": 100 * (1 - first["nv_ms"] / target["mx_ms"]) if first else None,
        "matching_observations": count,
    }


def sustained(mx, nv):
    """Matched 100-update means, excluding setup and the NV extra time budget."""
    row = {k: mx[k] for k in ("experts", "opt", "seed")}
    windows = []
    for label, record in (("mx", mx), ("nv", nv)):
        fixed = record["fixed"]
        assert [p["step"] for p in fixed] == list(range(100, learning.END + 1, 100))
        times = [(b["ms"] - a["ms"]) / 100 for a, b in pairwise(fixed)]
        assert min(times) > 0
        windows.append(times)
        for p in (50, 95, 99):
            row[f"{label}_p{p}_ms"] = quantile(times, p / 100)
    ratios = [a / b for a, b in zip(*windows, strict=True)]
    row.update(
        speed=mx["fixed"][-1]["ms"] / nv["fixed"][-1]["ms"],
        windows=len(ratios),
        above_130=sum(r >= 1.30 for r in ratios),
        min_speed=min(ratios),
        max_speed=max(ratios),
    )
    return row


def run(root=ROOT, *, partial=False, corpus=None):
    tables = {
        "points": [],
        "crossings": [],
        "runtime": [],
        "sustained": [],
        "summary": [],
        "sensitivity": [],
        "progress": [],
    }
    shared = {}
    for e in (64, 128):
        for opt in ("muon", "adamw"):
            folder = root / f"e{e}_{opt}"
            controls = []
            pairs = []
            for seed in learning.SEEDS:
                control = None
                for arm in ("mx", "publish"):
                    path = folder / f"{arm}{seed}.json"
                    if partial and not path.is_file():
                        continue
                    record = audit(load(path), root, e, opt, seed, arm, corpus)
                    identity = tuple(
                        record[k]
                        for k in (
                            "init",
                            "zero",
                            "data",
                            "validation",
                            "device",
                            "permutation",
                        )
                    )
                    assert shared.setdefault((e, seed), identity) == identity
                    tables["progress"].append(
                        dict(
                            learning.performance(record),
                            last_loss=record["fixed"][-1]["native"][0],
                        )
                    )
                    if arm == "mx":
                        control = record
                        controls.append(record)
                    else:
                        assert control is not None
                        learning.match(control, record)
                        tables["sustained"].append(sustained(control, record))
                        tables["runtime"].extend(
                            learning.performance(d) for d in (control, record)
                        )
                        points = list(learning.points(control, record))
                        pairs.extend(points)
                        tables["crossings"].extend(
                            crossing(points, v) for v in ("native", "bf16")
                        )
            tables["points"].extend(pairs)
            if pairs or len(controls) == 3:
                assert len(controls) == 3
                for k in ("init", "data", "permutation"):
                    assert len({c[k] for c in controls}) == 3
                margins = load(folder / "margins.json")
                assert margins == [
                    stdev(c["fixed"][-1]["native"][i] for c in controls)
                    for i in range(2)
                ]
                if len(pairs) == 3 * 35:
                    tables["summary"].extend(learning.comparisons(pairs, margins))
                    tables["sensitivity"].extend(learning.sensitivity(pairs))
    return tables


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--partial", action="store_true")
    p.add_argument("--verify-data", action="store_true")
    a = p.parse_args()
    tables = run(partial=a.partial, corpus=CORPUS if a.verify_data else None)
    learning.save(ROOT, tables)
    print(len(tables["progress"]), "arms", len(tables["runtime"]) // 2, "pairs")


if __name__ == "__main__":
    main()
