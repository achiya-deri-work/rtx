"""Audit the H128 paired learning data and build per-seed and cohort tables."""

import argparse
import csv
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path
from statistics import mean, stdev

import numpy as np

ROOT = Path("docs/nvfp4_goal/published_grid/model/learning")
END = 3000
SEEDS = (711, 712, 713)
LATE = tuple(range(2600, 3100, 100))
T95 = 2.919986


def load(path):
    return json.loads(path.read_text())


def valid(pair):
    loss, acc = pair
    return 0 < loss < math.inf and 0 <= acc <= 1


def validator(corpus):
    src = np.load(corpus, mmap_mode="r")
    assert src.ndim == 1

    @lru_cache(None)
    def digest(tokens, n):
        size = (tokens // 512) * 513
        assert len(src) >= (4500 + 16) * size
        data = src[: n * size] if n else src[-16 * size :]
        return hashlib.sha256(np.ascontiguousarray(data, dtype=np.int64)).hexdigest()

    return digest


def audit(
    d,
    e,
    opt,
    seed,
    key,
    verify=None,
    *,
    study=ROOT,
    prefix=None,
    pool=None,
    time_control=None,
    changed_forward=False,
):
    assert (d["experts"], d["opt"], d["seed"], d["arm"]) == (e, opt, seed, key)
    assert (
        d["protocol"]
        == hashlib.sha256((study / "protocol.md").read_bytes()).hexdigest()
    )
    assert d["params"] == {64: 124283400, 128: 165584904}[e]
    assert d["tokens"] == (32768 if pool is not None else e * 64)
    assert d["torch"] == "2.15.0+cu132"
    assert valid(d["zero"]) and d["peak_bytes"] >= d["resident_bytes"] > 0
    assert d["ids_bytes"] == 4516 * (d["tokens"] // 512) * 513 * 8
    if verify:
        for name, step in [("data", END), ("validation", 0), ("consumed", d["step"])]:
            assert d[name] == verify(d["tokens"], step), name
    if seed == 711:
        gpu = int(e == 64)
        orig = (
            pool if pool is not None else load(ROOT.parent / f"pum{e}{opt}mx{gpu}.json")
        )
        for name in ("init", "device", "validation"):
            assert orig[name] == d[name]
        if pool is None or opt == "muon":
            expected = orig["history"][key] if prefix is None else prefix
            if changed_forward:
                assert key == "publish" and len(expected) == 524
                assert expected != d["history"][:524]
            else:
                assert expected == d["history"][:524]
    assert END <= d["step"] <= 4500 and len(d["history"]) == d["step"]
    assert all(valid((l, a)) and 0 <= n < math.inf for l, a, n in d["history"])
    elapsed = {100: 0.0}
    prev = 100
    for n, ms in d["intervals"]:
        assert n > prev and math.isfinite(ms) and ms > 0
        elapsed[n] = elapsed[prev] + ms
        prev = n
    assert prev == d["step"]
    assert [p["step"] for p in d["fixed"]] == list(range(100, END + 1, 100))
    assert all(p["refstep"] == p["step"] for p in d["fixed"])
    for p in d["fixed"] + d["budget"]:
        assert elapsed[p["step"]] == p["ms"] and valid(p["native"]) and valid(p["bf16"])
    if time_control is None:
        time_control = key == "mx"
    if time_control:
        assert d["step"] == END and not d["budget"] and d["data"] == d["consumed"]
    else:
        assert tuple(p["refstep"] for p in d["budget"]) == LATE
        assert d["step"] == max(d["budget"][-1]["step"], END)
    return d


def match(mx, nv):
    for k in (
        "seed",
        "opt",
        "experts",
        "params",
        "device",
        "validation",
        "data",
        "init",
        "zero",
        "torch",
        "protocol",
    ):
        assert mx[k] == nv[k], k
    for m, n in zip(mx["fixed"][-5:], nv["budget"], strict=True):
        assert m["step"] == n["refstep"] and abs(n["ms"] / m["ms"] - 1) <= 0.002


def performance(d):
    norms = [h[2] for h in d["history"][100:END]]
    elapsed = d["fixed"][-1]["ms"]
    return {
        "experts": d["experts"],
        "opt": d["opt"],
        "seed": d["seed"],
        "arm": d["arm"],
        "step": d["step"],
        "fixed_seconds": elapsed / 1000,
        "targets_s": (END - 100) * d["tokens"] * 1000 / elapsed,
        "peak_mib": d["peak_bytes"] / 2**20,
        "resident_mib": d["resident_bytes"] / 2**20,
        "eval_parameters_mib": d["eval_model_bytes"] / 2**20,
        "ids_mib": d["ids_bytes"] / 2**20,
        "setup_s": d["setup_s"],
        "max_norm": max(norms),
        "clipped": mean(int(n > 1) for n in norms),
    }


def points(mx, nv):
    for basis, n in [("data", p) for p in nv["fixed"]] + [
        ("time", p) for p in nv["budget"]
    ]:
        m = mx["fixed"][n["refstep"] // 100 - 1]
        row = {
            "experts": mx["experts"],
            "opt": mx["opt"],
            "seed": mx["seed"],
            "basis": basis,
            "mx_step": m["step"],
            "nv_step": n["step"],
            "mx_ms": m["ms"],
            "nv_ms": n["ms"],
        }
        for mode in ("native", "bf16"):
            for metric, i, factor in (("loss", 0, 1), ("accuracy", 1, 100)):
                for arm, p in (("mx", m), ("nv", n)):
                    row[f"{mode}_{metric}_{arm}"] = factor * p[mode][i]
        yield row


def comparisons(group, margins):
    for basis, window, refs in (
        ("data", "600", (600,)),
        ("data", "end", (3000,)),
        ("data", "late", LATE),
        ("time", "end", (3000,)),
        ("time", "late", LATE),
    ):
        subset = [r for r in group if r["basis"] == basis and r["mx_step"] in refs]
        assert len(subset) == 3 * len(refs)
        for view in ("native", "bf16"):
            summary = {
                "experts": group[0]["experts"],
                "opt": group[0]["opt"],
                "basis": basis,
                "window": window,
                "view": view,
            }
            for metric in ("loss", "accuracy"):
                left, right = (
                    [
                        mean(
                            r[f"{view}_{metric}_{arm}"]
                            for r in subset
                            if r["seed"] == s
                        )
                        for s in SEEDS
                    ]
                    for arm in ("mx", "nv")
                )
                diffs = [b - a for a, b in zip(left, right, strict=True)]
                summary.update(
                    {
                        f"{metric}_mx": mean(left),
                        f"{metric}_nv": mean(right),
                        f"{metric}_delta": mean(diffs),
                        f"{metric}_sd": stdev(diffs),
                        f"{metric}_wins": sum(
                            x < 0 if metric == "loss" else x > 0 for x in diffs
                        ),
                        **{
                            f"{metric}_{s}": v
                            for s, v in zip(SEEDS, diffs, strict=True)
                        },
                    }
                )
            test = basis == "data" and window == "end" and view == "native"
            loss = summary["loss_delta"] + T95 * summary["loss_sd"] / math.sqrt(3)
            acc = summary["accuracy_delta"] - T95 * summary["accuracy_sd"] / math.sqrt(
                3
            )
            summary.update(
                {
                    "loss_margin": margins[0] if test else "",
                    "accuracy_margin": 100 * margins[1] if test else "",
                    "loss_upper": loss if test else "",
                    "accuracy_lower": acc if test else "",
                    "within_margins": (loss < margins[0] and acc > -100 * margins[1])
                    if test
                    else "",
                }
            )
            yield summary


def sensitivity(group):
    """Omit the same reference step across seeds, keeping paired comparisons."""
    for basis in ("data", "time"):
        late = [r for r in group if r["basis"] == basis and r["mx_step"] in LATE]
        for omit in LATE:
            kept = [r for r in late if r["mx_step"] != omit]
            assert len(kept) == len(SEEDS) * (len(LATE) - 1)
            row = {
                "experts": group[0]["experts"],
                "opt": group[0]["opt"],
                "basis": basis,
                "omitted_mx_step": omit,
            }
            for metric in ("loss", "accuracy"):
                key = f"native_{metric}"
                row[f"{metric}_delta"] = mean(
                    r[f"{key}_nv"] - r[f"{key}_mx"] for r in kept
                )
            yield row


def run(root, verify_data=False, partial=False):
    verify = (
        validator(Path("training_data/tinystories-train-00000.byte_tokens.npy"))
        if verify_data
        else None
    )
    tables = {"runtime": [], "points": [], "summary": [], "sensitivity": []}
    same = {}
    for e in (64, 128):
        for opt in ("muon", "adamw"):
            folder = root / f"e{e}_{opt}"
            group = []
            controls = []
            for seed in SEEDS:
                files = [folder / f"{key}{seed}.json" for key in ("mx", "publish")]
                if partial and not all(p.is_file() for p in files):
                    continue
                mx, nv = [
                    audit(load(p), e, opt, seed, key, verify)
                    for p, key in zip(files, ("mx", "publish"), strict=True)
                ]
                match(mx, nv)
                controls.append(mx)
                pair = (
                    mx["init"],
                    mx["zero"],
                    mx["validation"],
                    mx["data"],
                    mx["device"],
                )
                assert same.setdefault((e, seed), pair) == pair
                group.extend(points(mx, nv))
                tables["runtime"].extend(performance(d) for d in (mx, nv))
            tables["points"].extend(group)
            if len(controls) == 3:
                assert len({c["init"] for c in controls}) == 3
                for k in ("validation", "data", "device", "torch"):
                    assert len({c[k] for c in controls}) == 1
                margins = load(folder / "margins.json")
                assert margins == [
                    stdev(c["fixed"][-1]["native"][i] for c in controls)
                    for i in range(2)
                ]
                tables["summary"].extend(comparisons(group, margins))
                tables["sensitivity"].extend(sensitivity(group))
    return tables


def save(root, tables):
    (root / "curves.js").write_text(
        "const study = "
        + json.dumps(tables, allow_nan=False, separators=(",", ":"))
        + ";\n"
    )
    for name, rows in tables.items():
        if not rows:
            continue
        with (root / f"{name}.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", nargs="?", type=Path, default=ROOT)
    p.add_argument("--verify-data", action="store_true")
    a = p.parse_args()
    tables = run(a.root, a.verify_data)
    save(a.root, tables)
    for row in tables["summary"]:
        if row["window"] == "late" and row["view"] == "native":
            print(
                row["experts"],
                row["opt"],
                row["basis"],
                round(row["loss_delta"], 6),
                round(row["accuracy_delta"], 4),
            )
