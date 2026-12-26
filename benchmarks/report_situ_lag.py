"""Check matched data, scales and endpoint limits for the delay experiment."""

import argparse
from pathlib import Path

from . import report_situ_directional as fresh
from . import train_situ_lag as run
from .report_nvfp4_tail import write

metric = fresh.shared
control = run.control


def validate_range(d):
    checks = d["telemetry"]
    steps = sorted(r["step"] for r in d["fixed"] + d["budget"])
    assert [x[0] for x in checks] == steps
    previous = [0.0] * 8
    for _, current, published, high in checks:
        for x, p, h, old in zip(current, published, high, previous, strict=True):
            assert 0 < x < float("inf") and 0 < p < float("inf")
            assert old <= h <= 1792 / 768 and 2 * x / p <= h * (1 + 1e-7)
        previous = high
    return max(previous)


def verify(d, ref, mx, nv):
    fresh.verify(ref, mx, nv)
    metric.match(mx, d)
    assert d["recipe"] == "delayed_directional"
    assert d["lag_source"] == control.signature(Path(run.__file__))
    assert d["lag_protocol"] == control.signature(run.ROOT / "protocol.md")
    ref_path = run.study.ROOT / f"{d['opt']}{d['seed']}.json"
    assert d["lag_control"] == control.signature(ref_path)
    assert all(
        d[k] == ref[k]
        for k in (
            "mx",
            "nv",
            "banks",
            "counts",
            "study",
            "source",
            "kernel",
            "reference",
            "independent_norms",
        )
    )
    assert d["history"][0] == ref["history"][0]
    assert d["history"][1:100] != ref["history"][1:100]
    assert d["consumed"] == metric.stream_hash(metric.CORPUS, d["seed"], d["step"])
    metric.audit(
        d,
        128,
        d["opt"],
        d["seed"],
        "publish",
        study=control.ROOT,
        pool=metric.load(control.REFERENCE) if d["opt"] == "muon" else nv,
        changed_forward=True,
    )
    return validate_range(d)


def report(folder, partial=False):
    effects = []
    summary = []
    changes = []
    for opt in ("muon", "adamw"):
        groups = {"fresh": [], "delayed": []}
        controls = []
        contrasts = []
        for seed in metric.SEEDS:
            f = folder / f"{opt}{seed}.json"
            if partial and not f.is_file():
                continue
            mp, np = run.study.paths(opt, seed)
            mx = metric.earlier.checked(mp, opt, seed, "mx")
            nv = metric.earlier.checked(np, opt, seed, "nv")
            ref = metric.load(run.study.ROOT / f.name)
            d = metric.load(f)
            peak = verify(d, ref, mx, nv)
            controls.append(mx)
            paired = []
            for key, record in (("fresh", ref), ("delayed", d)):
                data = list(metric.points(mx, record))
                groups[key].extend(data)
                paired.append(list(metric.late_pairs(data)))
            rows = list(metric.earlier.effects(*paired))
            contrasts.extend(rows)
            effects.extend(
                {**row, "largest_growth": peak, "updates": d["step"]} for row in rows
            )
            print(
                opt,
                seed,
                "maximum growth",
                round(peak, 5),
                "late loss delta",
                round(rows[0]["native_loss"], 6),
                "accuracy points",
                round(rows[0]["native_accuracy"], 4),
                flush=True,
            )
        if len(controls) == 3:
            margins = control.frozen(controls)
            assert margins == metric.load(control.ROOT / opt / "margins.json")
            for key, group in groups.items():
                summary.extend(
                    {**r, "recipe": key} for r in metric.comparisons(group, margins)
                )
            changes.extend(metric.earlier.combine(contrasts))
    if not partial:
        assert len(effects) == 12 and len(summary) == 40 and len(changes) == 4
    for key, rows in (("effects", effects), ("summary", summary), ("changes", changes)):
        if rows:
            write(folder / f"{key}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=run.ROOT)
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    report(args.folder, args.partial)
