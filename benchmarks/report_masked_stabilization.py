"""Audit paired E32 bidirectional interventions with fixed QK RMSNorm."""

import argparse
import json
from pathlib import Path
from statistics import mean, median, stdev

from .report_e32_masked import OPTS, SEEDS, measurements, verify_corpus, write

VARIANTS = ("tanhnorm", "derf", "dyt", "sink")
CONTROL = Path("docs/nvfp4_goal/masked_e32/per_sample")


def pair(trial, base, screen, board, seed, variant):
    assert "stabilization" not in base
    assert trial["stabilization"] == variant and variant in VARIANTS
    assert trial["base_init"] == base["init"]
    assert (trial["init"] == base["init"]) == (variant in ("sink", "tanhnorm"))
    for field in (
        "data",
        "validation",
        "task",
        "preparation",
        "plans",
        "counts",
        "screen_hash",
        "router",
        "device",
        "torch",
        "orders",
        "shape",
        "stack",
    ):
        assert trial[field] == base[field], field
    for field in ("embedding", "shared_adjoint"):
        assert field not in trial and field not in base
    timing, rows = measurements(
        trial, screen, board, seed, sample=True, variant=variant
    )
    _, ref = measurements(base, screen, board, seed, sample=True)
    for arm in ("mx", "publish"):
        assert trial["history"][arm] != base["history"][arm]
    for row, old in zip(rows, ref, strict=True):
        assert row["mode"] == old["mode"] and row["step"] == old["step"]
        row["variant"] = variant
        for arm in ("nv", "mx"):
            row[arm + "_change"] = row[arm + "_loss"] - old[arm + "_loss"]
            row[arm + "_acc_change_pp"] = 100 * (row[arm + "_acc"] - old[arm + "_acc"])
        row["rms_gap"] = old["delta_loss"]
        row["interaction"] = row["delta_loss"] - old["delta_loss"]
    return {**timing, "variant": variant}, rows


def summarize(rows, times):
    entries = []
    for op, variant in dict.fromkeys((r["optimizer"], r["variant"]) for r in times):
        subset = [r for r in times if r["optimizer"] == op and r["variant"] == variant]
        for mode in ("validation", "common_mx"):
            final = [
                r
                for r in rows
                if r["optimizer"] == op
                and r["variant"] == variant
                and r["step"] == 1500
                and r["mode"] == mode
            ]
            assert [r["seed"] for r in final] == [r["seed"] for r in subset]
            result = {
                "optimizer": op,
                "variant": variant,
                "mode": mode,
                "seeds": len(final),
            }
            for field in (
                "mx_loss",
                "nv_loss",
                "mx_acc",
                "nv_acc",
                "mx_change",
                "nv_change",
                "nv_acc_change_pp",
                "rms_gap",
                "delta_loss",
                "interaction",
            ):
                result[field] = mean(r[field] for r in final)
            result["interaction_sd"] = (
                stdev(r["interaction"] for r in final) if len(final) > 1 else None
            )
            result["narrower"] = sum(r["interaction"] < 0 for r in final)
            result["nv_better"] = sum(r["nv_change"] < 0 for r in final)
            for field in (
                "ref_ktps",
                "nv_ktps",
                "paired",
                "ref_peak_mib",
                "nv_peak_mib",
                "mx_clip_rate",
                "publish_clip_rate",
                "mx_max_grad",
                "publish_max_grad",
            ):
                result[field] = median(r[field] for r in subset)
            entries.append(result)
    return entries


def report(root, *, control=CONTROL, seeds=SEEDS, variants=VARIANTS, corpus=None):
    assert len(seeds) == len(set(seeds)) and set(seeds) <= set(SEEDS)
    assert len(variants) == len(set(variants)) and set(variants) <= set(VARIANTS)
    screens = [
        control.parent / "maskstack0.json",
        control.parents[1] / "quant_prep/e32_decoder/stack/stack1.json",
    ]
    rows, times = [], []
    identities, initials = {}, {}
    for board, opt in enumerate(OPTS):
        screen = screens[board].read_bytes()
        for variant in variants:
            for seed in seeds:
                base = json.loads((control / f"mlm{seed}{opt}{board}.json").read_text())
                trial = json.loads(
                    (root / f"stab-{opt}-{variant}-{seed}.json").read_text()
                )
                timing, curve = pair(trial, base, screen, board, seed, variant)
                key = tuple(
                    base[k] for k in ("init", "data", "validation", "torch", "task")
                )
                assert identities.setdefault(seed, key) == key
                assert (
                    initials.setdefault((seed, variant), trial["init"]) == trial["init"]
                )
                times.append(timing)
                rows.extend(curve)
    assert len({v[0] for v in identities.values()}) == len(seeds)
    assert len({v[1] for v in identities.values()}) == len(seeds)
    assert len({v[2] for v in identities.values()}) == 1
    if corpus:
        verify_corpus(corpus, identities)
    table = summarize(rows, times)
    prefix = "" if tuple(variants) == VARIANTS else "_".join(variants) + "_"
    write(root / f"{prefix}updates.csv", times)
    write(root / f"{prefix}curves.csv", rows)
    write(root / f"{prefix}summary.csv", table)
    for r in table:
        if r["mode"] == "validation":
            print(
                r["optimizer"],
                r["variant"],
                r["seeds"],
                *[
                    round(r[k], 5)
                    for k in (
                        "mx_loss",
                        "nv_loss",
                        "nv_change",
                        "interaction",
                        "paired",
                    )
                ],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS, choices=SEEDS)
    p.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    p.add_argument("--corpus", type=Path)
    report(**vars(p.parse_args()))
