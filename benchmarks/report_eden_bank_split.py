"""Report the four paired projection policies with MXFP8 SiTU held fixed."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from .eden_bank_split import SPLIT, dest, validate
from .eden_banks import paired
from .eden_matrix import OPTIMIZERS, SEEDS
from .plot_eden_factorial import render, series
from .report_eden_banks_cross import endpoints, load
from .report_eden_duration import METRICS, quality
from .report_eden_matrix import write

ARMS = ("mx", "qkv", "o", "projection")
LABELS = {
    "DESCRIPTION": "Only QKV and O precision changes. Shared and routed SiTU remain MXFP8.",
    "P_TITLE": "QKV effect at each O precision",
    "S_TITLE": "O effect at each QKV precision",
    "P_LABEL": "NV QKV",
    "S_LABEL": "NV O",
    "P_HINT": "Switch QKV alone while holding O at the indicated precision.",
    "S_HINT": "Switch O alone while holding QKV at the indicated precision.",
}


def audit(base, root):
    controls = load(base / "e36", base / "e36_cross")
    runs = {}
    for opt in OPTIMIZERS:
        for seed in SEEDS:
            for case in ("mx", "projection"):
                runs[opt, case, seed] = controls[opt, case, seed]
            for case in SPLIT:
                row = json.loads(dest(root, opt, case, seed).read_text())
                runs[opt, case, seed] = validate(
                    row, controls[opt, "mx", seed], opt, case, seed
                )
    paired(list(runs.values()))
    return runs


def effects(mx, q, o, both):
    return {
        "joint": both - mx,
        "qkv_at_mx": q - mx,
        "qkv_at_nv": both - o,
        "o_at_mx": o - mx,
        "o_at_nv": both - q,
        "qkv_mean": ((q - mx) + (both - o)) / 2,
        "o_mean": ((o - mx) + (both - q)) / 2,
        "o_minus_qkv": o - q,
        "interaction": (both - o) - (q - mx),
    }


def report(base, root):
    runs = audit(base, root)
    pairs, stats, points = endpoints(runs, ARMS)
    deltas, aggregate, charts = [], [], []
    for opt in OPTIMIZERS:
        curves = {
            s: {
                k: series(runs[opt, a, s]["records"])
                for a, k in zip(
                    ARMS, ("mx", "projection", "situ", "fixed"), strict=True
                )
            }
            for s in SEEDS
        }
        charts.append({"label": "E36 · MXFP8 SiTU", "optimizer": opt, "runs": curves})
        for metric in METRICS:
            for index, step in enumerate((*range(0, 601, 100), "late")):
                key = {"optimizer": opt, "metric": metric, "step": step}
                records = []
                for seed in SEEDS:
                    values = []
                    for arm in ARMS:
                        data = runs[opt, arm, seed]["records"]
                        windows = data[-3:] if step == "late" else [data[index]]
                        values.append(mean(quality(x)[metric] for x in windows))
                    row = effects(*values)
                    deltas.append({**key, "seed": seed, **row})
                    records.append(row)
                avg = key.copy()
                for k in records[0]:
                    avg[k] = mean(r[k] for r in records)
                    avg[k + "_sd"] = stdev(r[k] for r in records)
                aggregate.append(avg)
    for name, data in (
        ("seeds", pairs),
        ("summary", stats),
        ("trajectory", points),
        ("effects", deltas),
        ("means", aggregate),
    ):
        write(root, name, data)
    render(
        root,
        charts,
        title="E36 projection precision",
        heading="How do QKV and O affect learning?",
        note="Both panels keep SiTU at MXFP8 throughout.",
        targets=122880,
        starts=(200, 300, 400),
        initial=200,
        labels=LABELS,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    report(a.base, a.root)
