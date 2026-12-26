"""Audit D512 column packing, then summarize paired full-update and isolated timing."""

import argparse
import json
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import median

from . import report_gradient_window as parent

ROOT = parent.ROOT / "columns"


def validate(data, raw, base, screen, study):
    ref = json.loads(raw)
    assert data["control"] == sha256(raw).hexdigest()
    assert data["mode"] == "dx_first"
    for key in (
        "history",
        "final",
        "checks",
        "opt",
        "seed",
        "study",
        "device",
        "torch",
    ):
        assert data[key] == ref[key], key
    assert data["source"].items() >= ref["source"].items()
    parent.validate_training(data, screen, study, base)


def isolated(data, *, shared=False):
    groups = data["groups_us"]
    assert len(groups) == 4 and data["replays"] == 384 and data["gap"] == 4
    names = ("mixed", "nv", "serial", "paired", "dx_first", "gemms", "dw_first")
    if shared:
        names = (
            "mixed",
            "nv",
            "dx_first",
            "shared",
            "shared_dw",
            "vector",
            "vector_dw",
        )
    for g in groups:
        assert set(g) == set(names)
        assert all(
            len(row) == 4 and all(isfinite(t) and t > 0 for t in row)
            for row in g.values()
        )
    for name in names:
        times = [median(g[name]) for g in groups]
        yield {
            "mode": name,
            **parent.distribution([t for g in groups for t in g[name]], "us"),
            "mixed_over_candidate": parent.ratio(
                [median(g["mixed"]) / t for g, t in zip(groups, times, strict=True)]
            ),
            **{f"g{i}_us": t for i, t in enumerate(times)},
        }


def report(root=ROOT, out=ROOT):
    sweep = json.loads((root / "modes.json").read_bytes())
    groups = []
    seeds = []
    source = None
    windows = []
    for opt in parent.ref.LOCKED:
        for seed in parent.ref.SEEDS:
            base, screen, study = parent.load_screen(parent.ROOT, opt, seed)
            filename = f"{opt}{seed}.json"
            data = json.loads((root / filename).read_bytes())
            raw = (parent.ROOT / "follow" / filename).read_bytes()
            validate(data, raw, base, screen, study)
            if opt == "muon":
                assert (
                    sweep["device"] == data["device"]
                    and sweep["torch"] == data["torch"]
                )
            if source is None:
                source = data["source"]
            assert data["source"] == source
            for r in data["rows"]:
                windows.append(
                    {
                        "optimizer": opt,
                        "seed": seed,
                        "arm": r["key"],
                        "group": r["group"],
                        "step": r["step"],
                        "count": r["count"],
                        "wall_ms": r["wall_ms"],
                        "gpu_ms": r["gpu_ms"],
                        "host_excess_ms": r["count"] * (r["wall_ms"] - r["gpu_ms"]),
                    }
                )
            for arm in parent.ARMS:
                groups.extend(parent.grouped(data, arm))
                seeds.append(parent.per_seed(data, arm))
    summary = []
    for opt in parent.ref.LOCKED:
        for arm in parent.ARMS[1:]:
            g = [r for r in groups if r["optimizer"] == opt and r["arm"] == arm]
            s = [r for r in seeds if r["optimizer"] == opt and r["arm"] == arm]
            rates = [min(r["wall_ms_vs_mx"], r["gpu_ms_vs_mx"]) for r in g]
            summary.append(
                {
                    "optimizer": opt,
                    "arm": arm,
                    "paired_wall": parent.ratio([r["wall_ms_vs_mx"] for r in g]),
                    "paired_gpu": parent.ratio([r["gpu_ms_vs_mx"] for r in g]),
                    "minimum": min(rates),
                    "pass": sum(t >= 1.25 for t in rates),
                    "median_total_wall": median(r["wall_ms_vs_mx"] for r in s),
                    "median_total_gpu": median(r["gpu_ms_vs_mx"] for r in s),
                    "peak_setup_mib": max(r["setup_peak_mib"] for r in s),
                }
            )
    parent.write(out / "isolated.csv", list(isolated(sweep)))
    extra = json.loads((root / "shared.json").read_bytes())
    assert all(sweep[k] == extra[k] for k in ("torch", "device"))
    parent.write(out / "shared.csv", list(isolated(extra, shared=True)))
    parent.write(out / "groups.csv", groups)
    parent.write(out / "seeds.csv", seeds)
    parent.write(out / "windows.csv", windows)
    parent.write(out / "summary.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=ROOT)
    a = p.parse_args()
    report(a.root, a.root)
