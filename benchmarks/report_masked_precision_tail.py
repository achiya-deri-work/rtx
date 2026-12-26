"""Verify precision-switch outputs and compare prefixes and tails at common readout."""

import argparse
import json
from hashlib import sha256
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

from .report_e32_masked import OPTS, SEEDS
from .report_e32_traces import write
from .report_masked_dense import ROOT, verify

TAILS = (12, 93, 372)
SPLITS = ("held", "extra")
PRECISIONS = {"A": "mx", "B": "nv"}


def validate(file, width, opt, seed, tails=TAILS):
    result = json.loads(file.read_bytes())
    base = ROOT / f"d{width}"
    raw = (base / f"{opt}{seed}.json").read_bytes()
    ref = json.loads(raw)
    verify(
        ref,
        opt,
        seed,
        width=width,
        screen=sha256((base / "plans.json").read_bytes()).hexdigest(),
    )
    assert result["archive"] == sha256(raw).hexdigest()
    assert result["group_dense_muon"] == (opt == "muon")
    assert result["roles"] == {"A": "mx", "B": "publish"}
    assert result["width"] == width
    for k in ("opt", "seed", "device", "torch", "init", "data", "validation"):
        assert result[k] == ref[k]
    val = result["extra"]
    assert val["start"] >= 1500 * 8192 and val["stop"] - val["start"] == 128 * 8192
    assert val["seed"] == 19874 and val["targets"] == 128 * 16 * 77
    assert set(result["tails"]) == {str(n) for n in tails}
    for k in PRECISIONS:
        points = [r for r in ref["rows"] if r["arm"] == k]
        assert result["controls"][k] == [[r["step"], r["native"]] for r in points]
        assert result["final"][k][k]["held"] == points[-1]["native"]
        if k == "B":
            assert result["final"][k]["A"]["held"] == points[-1]["common"]
        assert len({x[k]["rng"] for x in result["tails"].values()}) == 1
        for n in tails:
            history = result["tails"][str(n)][k]["history"]
            assert len(history) == n and all(
                0 < loss < 100 and 0 <= acc <= 1 and isfinite(norm) and norm > 0
                for loss, acc, norm in history
            )
    return result


def readings(r):
    for n in (0, *sorted(map(int, r["tails"]))):
        for dest, finish in PRECISIONS.items():
            scores = r["final"][dest] if not n else r["tails"][str(n)][dest]["scores"]
            pre = dest if not n else ("B" if dest == "A" else "A")
            for readout, split in product(PRECISIONS, SPLITS):
                loss, acc = scores[readout][split]
                assert 0 < loss < 100 and 0 <= acc <= 1
                yield {
                    "width": r["width"],
                    "opt": r["opt"],
                    "seed": r["seed"],
                    "split": split,
                    "prefix": PRECISIONS[pre],
                    "tail_steps": n,
                    "finish": finish,
                    "readout": PRECISIONS[readout],
                    "loss": loss,
                    "acc": acc,
                }


def effects(rows, tails=TAILS):
    for opt, split, seed in product(OPTS, SPLITS, SEEDS):
        scores = {
            (r["tail_steps"], r["finish"], r["readout"]): r
            for r in rows
            if (r["opt"], r["split"], r["seed"]) == (opt, split, seed)
        }
        assert len(scores) == 4 * (1 + len(tails))
        for n, evaluator in product(tails, ("mx", "nv")):
            # mm, nn, nm, mn describe prefix then suffix at one fixed readout.
            mm, nn, nm, mn = [
                scores[t, precision, evaluator]
                for t, precision in [(0, "mx"), (0, "nv"), (n, "mx"), (n, "nv")]
            ]
            vals = [r["loss"] for r in (mm, nn, nm, mn)]
            a, b, c, d = vals
            yield {
                "width": mm["width"],
                "opt": opt,
                "split": split,
                "seed": seed,
                "tail_steps": n,
                "readout": evaluator,
                "mm": a,
                "nn": b,
                "nm": c,
                "mn": d,
                "nn_minus_mm": b - a,
                "nm_minus_mm": c - a,
                "nm_minus_nn": c - b,
                "mn_minus_mm": d - a,
                "mn_minus_nn": d - b,
                "interaction": b - c - d + a,
                "prefix_effect": ((c - a) + (b - d)) / 2,
                "suffix_effect": ((d - a) + (b - c)) / 2,
                "nm_minus_mm_pp": 100 * (nm["acc"] - mm["acc"]),
                "nm_minus_nn_pp": 100 * (nm["acc"] - nn["acc"]),
                "mn_minus_nn_pp": 100 * (mn["acc"] - nn["acc"]),
            }


def matched_budget(rows):
    """Compare equal numbers of MXFP8 updates at the start and at the end."""
    lookup = {
        (r["opt"], r["split"], r["seed"], r["tail_steps"], r["finish"], r["readout"]): r
        for r in rows
    }
    assert len(lookup) == len(rows)
    for opt, split, budget, readout in product(
        OPTS, SPLITS, (*TAILS, 1128, 1407, 1488), ("mx", "nv", "native")
    ):

        def select(n, finish, metric, readout=readout, opt=opt, split=split):
            evaluator = finish if readout == "native" else readout
            return [
                lookup[opt, split, seed, n, finish, evaluator][metric] for seed in SEEDS
            ]

        line = {"opt": opt, "split": split, "mx_updates": budget, "readout": readout}
        for metric in ("loss", "acc"):
            first = select(1500 - budget, "nv", metric)
            last = select(budget, "mx", metric)
            mx = select(0, "mx", metric)
            nv = select(0, "nv", metric)
            for name, vals in (
                ("first", first),
                ("last", last),
                ("mx", mx),
                ("nv", nv),
            ):
                line[f"{name}_{metric}"] = mean(vals)
            for name, values, base in (
                ("first_minus_last", first, last),
                ("first_minus_nv", first, nv),
                ("last_minus_nv", last, nv),
                ("first_minus_mx", first, mx),
            ):
                diffs = [x - y for x, y in zip(values, base, strict=True)]
                tag = f"{name}_{metric}"
                line[tag] = mean(diffs)
                line[tag + "_sd"] = stdev(diffs)
                line[tag + "_wins"] = sum(
                    x < 0 if metric == "loss" else x > 0 for x in diffs
                )
        yield line


def verify_extra(path, window):
    import numpy as np

    from .e32_masked import corrupt

    data = np.load(path, mmap_mode="r")
    assert window["stop"] == len(data) - 16 * 8192
    extra = data[window["start"] : window["stop"]].reshape(128, 16, 512)
    assert sha256(extra).hexdigest() == window["bytes"]
    assert sha256(corrupt(extra, window["seed"])).hexdigest() == window["inputs"]


def report(folder, width, early, corpus=None):
    tails = TAILS
    runs = [
        validate(folder / f"d{width}{opt}{seed}.json", width, opt, seed)
        for opt, seed in product(OPTS, SEEDS)
    ]
    assert all(
        r["extra"] == runs[0]["extra"] and r["validation"] == runs[0]["validation"]
        for r in runs
    )
    if corpus:
        verify_extra(corpus, runs[0]["extra"])
    if early:
        early_tails = tuple(1500 - n for n in reversed(TAILS))
        for r in runs:
            seed, opt = r["seed"], r["opt"]
            second = validate(
                early / f"d{width}{opt}{seed}.json", width, opt, seed, early_tails
            )
            assert {k: v for k, v in second.items() if k != "tails"} == {
                k: v for k, v in r.items() if k != "tails"
            }
            for k in PRECISIONS:
                for f in early_tails:
                    assert (
                        second["tails"][str(f)][k]["rng"] == r["tails"]["12"][k]["rng"]
                    )
            r["tails"].update(second["tails"])
        tails = (*TAILS, *early_tails)
    rows = [row for r in runs for row in readings(r)]
    if early:
        write(folder / f"d{width}_budget.csv", list(matched_budget(rows)))
        if width == 512:
            template = (
                Path(__file__).with_name("plot_masked_precision_tail.html").read_text()
            )
            assert template.count("__DATA__") == 1
            (folder / "index.html").write_text(
                template.replace("__DATA__", json.dumps(rows, allow_nan=False))
            )
    comparisons = list(effects(rows, tails))
    summary = []
    for opt, split, n, evaluator in product(OPTS, SPLITS, tails, ("mx", "nv")):
        subset = [
            r
            for r in comparisons
            if (r["opt"], r["split"], r["tail_steps"], r["readout"])
            == (opt, split, n, evaluator)
        ]
        assert len(subset) == 3
        group = {
            "width": width,
            "opt": opt,
            "split": split,
            "tail_steps": n,
            "readout": evaluator,
        }
        for k in subset[0]:
            if k in group or k == "seed":
                continue
            values = [r[k] for r in subset]
            group[k] = mean(values)
            if "minus" in k:
                group[k + "_sd"] = stdev(values)
                group[k + "_negative"] = sum(x < 0 for x in values)
        summary.append(group)
        if evaluator == "mx":
            print(
                width,
                opt,
                split,
                n,
                *(
                    round(group[k], 5)
                    for k in (
                        "nn_minus_mm",
                        "nm_minus_mm",
                        "nm_minus_nn",
                        "mn_minus_mm",
                    )
                ),
                group["nm_minus_nn_negative"],
            )
    for name, entries in (
        ("scores", rows),
        ("paired", comparisons),
        ("means", summary),
    ):
        write(folder / f"d{width}_{name}.csv", entries)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--width", type=int, choices=(512, 1024), default=512)
    p.add_argument("--root", type=Path, default=ROOT / "precision_tail")
    p.add_argument("--early", type=Path)
    p.add_argument("--corpus", type=Path)
    args = p.parse_args()
    early = args.early
    if early is None and (args.root / "early" / f"d{args.width}adamw741.json").exists():
        early = args.root / "early"
    report(args.root, args.width, early, args.corpus)
