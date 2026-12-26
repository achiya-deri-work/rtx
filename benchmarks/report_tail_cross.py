"""Separate SiTU and attention projection changes without treating checkpoints as seeds."""

import argparse
from pathlib import Path
from statistics import mean, stdev

from . import report_tail_precision as audit
from . import tail_margins
from . import tail_precision as study
from .report_nvfp4_tail import write


def decompose(loss):
    p = loss["nv_proj"] - loss["mx"]
    s = loss["nv_situ"] - loss["mx"]
    both = loss["pre"] - loss["mx"]
    interaction = both - p - s
    return {
        "projection_only": p,
        "situ_only": s,
        "both": both,
        "interaction": interaction,
        "projection_average": p + 0.5 * interaction,
        "situ_average": s + 0.5 * interaction,
    }


def report(root):
    frozen = tail_margins.check(root)
    dest = root / "cross"
    dest.mkdir(exist_ok=True)
    effects = []
    by_seed = []
    for seed in study.SEEDS:
        runs = {k: study.read(root, k, seed) for k in study.ARMS}
        for name, r in runs.items():
            study.match(r, runs["mx"])
            if r["init"] == r["final"]:
                raise ValueError("No change in weights")
            for row in r["records"]:
                if row["step"] and not (
                    row["grad_norm"] > 0
                    and row["max_norm"] >= row["grad_norm"]
                    and 0 <= row["clip_rate"] <= 1
                ):
                    raise ValueError("Invalid training record")
            by_seed.append({"arm": name, "seed": seed, **audit.scores(r)})
        if len({r["final"] for r in runs.values()}) != len(runs):
            raise ValueError("Duplicate final states")
        for end in range(500, 3001, 100):
            w = {arm: audit.window(r, end) for arm, r in runs.items()}
            for k in w["mx"]:
                deltas = decompose({arm: v[k] for arm, v in w.items()})
                effects.append({"seed": seed, "step": end, "metric": k, **deltas})
    means = []
    for end in range(500, 3001, 100):
        for metric in dict.fromkeys(r["metric"] for r in effects):
            group = [r for r in effects if r["step"] == end and r["metric"] == metric]
            avg = {
                k: mean(r[k] for r in group)
                for k in group[0]
                if k not in ("seed", "step", "metric")
            }
            means.append(
                {
                    "step": end,
                    "metric": metric,
                    **avg,
                    "interaction_sd": stdev(r["interaction"] for r in group),
                }
            )
    summary = []
    for arm in study.ARMS:
        rows = [v for v in by_seed if v["arm"] == arm]
        controls = [v for v in by_seed if v["arm"] == "mx"]
        deltas = [
            {k: v[k] - b[k] for k in ("native_loss", "native_accuracy")}
            for v, b in zip(rows, controls, strict=True)
        ]
        limits = audit.bounds(deltas, frozen)
        summary.append(
            {
                "arm": arm,
                **audit.aggregate(rows),
                **(limits if arm != "mx" else dict.fromkeys(limits)),
            }
        )
    for filename, values in (
        ("summary", summary),
        ("seeds", by_seed),
        ("effects", effects),
        ("means", means),
    ):
        write(dest / (filename + ".csv"), values)
    for r in means[-4:]:
        print(r)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=study.ROOT)
    report(parser.parse_args().root)
