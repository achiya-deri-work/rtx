"""Summarize repeated-draw diagnostics with equal weights for seeds and checkpoints."""

import json
from itertools import product
from math import isfinite
from statistics import mean

from . import probe_tail_batch as probe
from .report_nvfp4_tail import write
from .report_tail_mixed import effect

ROOT = probe.DEST
ARMS = probe.batch.CASES
KINDS = ("gradient", "clipped", "master_delta")
STEPS = probe.s.STEPS
SEEDS = probe.study.SEEDS


def report():
    rows = []
    for seed, n in product(SEEDS, STEPS):
        d = json.loads((ROOT / f"{seed}-{n}.json").read_text())
        meta = d["meta"]
        ref = probe.s.first.policy.control(probe.study.ROOT, "pre", seed)
        old = json.loads(
            (probe.DEST.parents[1] / "step_loss" / f"{seed}-{n}.json").read_text()
        )
        if (
            meta["source"],
            meta["board"],
            meta["seed"],
            meta["step"],
            meta["checks"],
        ) != (probe.source(), ref["board"], seed, n, old["meta"]["checks"]):
            raise ValueError("Source or snapshot changed")
        if [
            (t["seed"], t["step"], t["pair"], t["arm"], t["kind"]) for t in d["rows"]
        ] != list(product([seed], [n], range(probe.PAIRS), ARMS, KINDS)):
            raise ValueError("Incomplete grid")
        for t in d["rows"]:
            if abs(t["avg_error_ratio"] ** 2 - (1 + t["alignment"]) / 2) > 1e-5:
                raise ValueError("Error identity failed")
        rows.extend(d["rows"])
    keys = list(rows[0])[5:]
    if not all(isfinite(r[k]) for k in keys for r in rows):
        raise ValueError("Invalid statistic")
    summary = []
    estimates = []
    seeds = []
    for n, arm, kind in product((*STEPS, 0), ARMS, KINDS):
        group = []
        for seed in SEEDS:
            samples = [
                r
                for r in rows
                if r["seed"] == seed
                and r["arm"] == arm
                and r["kind"] == kind
                and (not n or r["step"] == n)
            ]
            stats = {k: mean(r[k] for r in samples) for k in keys}
            group.append(stats)
            seeds.append({"step": n, "arm": arm, "kind": kind, "seed": seed, **stats})
        summary.append(
            {
                "step": n,
                "arm": arm,
                "kind": kind,
                **{k: mean(t[k] for t in group) for k in keys},
            }
        )
        for label, k1, k2 in (
            ("rel8-rel4", "rel8", "rel4"),
            ("draw8-draw4", "draw8", "draw4"),
            ("native-averaged", "rel8", "avg_rel"),
        ):
            estimates.append(
                {
                    "step": n,
                    "kind": kind,
                    **effect(arm, label, [t[k1] - t[k2] for t in group]),
                }
            )
    for name, table in (("summary", summary), ("seeds", seeds), ("changes", estimates)):
        write(ROOT / f"{name}.csv", table)
    for row in summary:
        if row["step"] == 0:
            print(
                row["arm"],
                row["kind"],
                *[
                    round(row[k], 4)
                    for k in (
                        "rel4",
                        "rel8",
                        "avg_rel",
                        "ref8_ratio",
                        "error8_ratio",
                        "avg_error_ratio",
                        "alignment",
                        "draw4",
                        "draw8",
                    )
                ],
            )


if __name__ == "__main__":
    report()
