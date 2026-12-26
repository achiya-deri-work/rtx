"""Audit the four local gradient/forward combinations at matched updates."""

import argparse
import json
from hashlib import sha256
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

from .report_e32_masked import OPTS, SEEDS
from .report_e32_traces import write
from .report_masked_dense import ROOT
from .report_masked_precision_tail import validate, verify_extra

DEFAULT = ROOT / "directions"
STEPS = tuple(range(12, 1501, 93))
CELLS = ("mm", "nm", "mn", "nn")


def contrasts(scores):
    """First letter chooses the forward value. Second chooses the gradient."""
    mm, nm, mn, nn = (scores[k] for k in CELLS)
    return {
        **scores,
        "forward_mx_grad": nm - mm,
        "forward_nv_grad": nn - mn,
        "grad_mx_forward": mn - mm,
        "grad_nv_forward": nn - nm,
        "forward_mean": ((nm - mm) + (nn - mn)) / 2,
        "grad_mean": ((mn - mm) + (nn - nm)) / 2,
        "interaction": nn - nm - mn + mm,
        "both": nn - mm,
    }


def load_pair(root, opt, seed):
    prior = validate(ROOT / "precision_tail" / f"d512{opt}{seed}.json", 512, opt, seed)
    ref = json.loads((ROOT / "d512" / f"{opt}{seed}.json").read_bytes())
    src = sha256(
        Path(__file__).with_name("masked_precision_directions.py").read_bytes()
    ).hexdigest()
    runs = {}
    for cross in (False, True):
        label = "cross" if cross else "control"
        r = json.loads((root / f"{opt}{seed}_{label}.json").read_bytes())
        assert r["cross"] is cross and r["source"] == src
        for field in (
            "archive",
            "init",
            "data",
            "validation",
            "extra",
            "seed",
            "opt",
            "device",
            "torch",
            "group_dense_muon",
        ):
            assert r[field] == prior[field]
        assert tuple(row["step"] for row in r["records"]) == STEPS
        if not cross:
            assert r["history"] == ref["history"] and r["final"] == prior["final"]
        for key, opposite in (("A", "B"), ("B", "A")):
            grad = opposite if cross else key
            assert r["rng"][key] == prior["tails"]["12"][grad]["rng"]
            history = r["history"][key]
            assert history[0][:2] == ref["history"][key][0][:2] and len(history) == 1500
            assert all(
                0 < loss < 100 and 0 <= acc <= 1 and isfinite(norm) and norm > 0
                for loss, acc, norm in history
            )
            if cross:
                assert history[0][2] != ref["history"][key][0][2]
            else:
                assert [t["native"][key] for t in r["records"]] == [
                    ref["start_scores"][key]
                ] + [v for _, v in prior["controls"][key]]
                if key == "B":
                    for t in ref["rows"]:
                        if t["arm"] == "B" and "common" in t:
                            assert (
                                t["common"]
                                == r["records"][STEPS.index(t["step"])]["common"]
                            )
            assert r["final"][key][key]["held"] == r["records"][-1]["native"][key]
            assert r["final"]["B"]["A"]["held"] == r["records"][-1]["common"]
            cell = ("m" if key == "A" else "n") + ("m" if grad == "A" else "n")
            runs[cell] = (key, r)
    assert set(runs) == set(CELLS)
    return runs


def observations(runs):
    for split in ("held", "extra"):
        for readout in ("mx", "nv", "native"):
            final = {}
            for cell, (key, r) in runs.items():
                use = {"mx": "A", "nv": "B", "native": key}[readout]
                final[cell] = r["final"][key][use][split]
            if split == "held" and readout != "nv":
                for i, step in enumerate(STEPS[:-1]):
                    values = {}
                    for cell, (key, r) in runs.items():
                        row = r["records"][i]
                        values[cell] = (
                            row["common"]
                            if readout == "mx" and key == "B"
                            else row["native"][key]
                        )
                    yield split, readout, step, values
            yield split, readout, 1500, final


def report(root, corpus=None):
    rows = []
    window = None
    for opt, seed in product(OPTS, SEEDS):
        runs = load_pair(root, opt, seed)
        observed = runs["mm"][1]["extra"]
        if window is None:
            window = observed
            if corpus:
                verify_extra(corpus, window)
        assert window == observed
        for split, readout, step, values in observations(runs):
            assert all(
                0 < loss < 100 and 0 <= acc <= 1 for loss, acc in values.values()
            )
            for i, metric in enumerate(("loss", "accuracy_pp")):
                s = {k: values[k][i] * (100 if i else 1) for k in CELLS}
                rows.append(
                    {
                        "opt": opt,
                        "seed": seed,
                        "split": split,
                        "readout": readout,
                        "step": step,
                        "metric": metric,
                        **contrasts(s),
                    }
                )
    groups = {}
    fields = ("opt", "split", "readout", "step", "metric")
    for r in rows:
        groups.setdefault(tuple(r[k] for k in fields), []).append(r)
    summary = []
    for keys, batch in groups.items():
        assert tuple(r["seed"] for r in batch) == SEEDS
        row = dict(zip(fields, keys, strict=True))
        for k in batch[0]:
            if k == "seed" or k in fields:
                continue
            values = [r[k] for r in batch]
            row[k] = mean(values)
            if k not in CELLS:
                row[k + "_sd"] = stdev(values)
                row[k + "_positive"] = sum(v > 0 for v in values)
        summary.append(row)
        if row["step"] == 1500 and row["metric"] == "loss":
            print(
                *keys,
                *(
                    round(row[k], 6)
                    for k in (
                        *CELLS,
                        "forward_mean",
                        "grad_mean",
                        "interaction",
                        "both",
                    )
                ),
            )
    write(root / "paired.csv", rows)
    write(root / "means.csv", summary)
    template = (
        Path(__file__).with_name("plot_masked_precision_directions.html").read_text()
    )
    assert template.count("__ROWS__") == 1
    plot = [
        {k: r[k] for k in (*fields, *CELLS)} | {"seed": r.get("seed", "all")}
        for r in rows + summary
    ]
    (root / "index.html").write_text(
        template.replace("__ROWS__", json.dumps(plot, allow_nan=False))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--corpus", type=Path)
    args = parser.parse_args()
    report(args.root, args.corpus)
