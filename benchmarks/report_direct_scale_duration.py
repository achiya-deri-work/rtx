"""Score four independent projection seeds against frozen MXFP8 margins."""

import argparse
from pathlib import Path
from statistics import mean, stdev
from unittest.mock import patch

from . import direct_scale_duration as study
from .report_eden_duration import paired
from .report_eden_matrix import write

T95 = 2.353363


def summarize(pairs, gate):
    if (
        sorted(row["seed"] for row in pairs) != list(study.SEEDS)
        or len({r["policy"] for r in pairs}) != 1
    ):
        raise ValueError("Require four independent seeds for one projection policy")
    result = {"policy": pairs[0]["policy"]}
    for k in pairs[0]:
        if k not in ("policy", "seed"):
            result[k] = mean(row[k] for row in pairs)
    for k, sign in (("loss", 1), ("accuracy_pp", -1)):
        delta = "delta_" + k
        result[delta + "_std"] = stdev(row[delta] for row in pairs)
        result[delta + "_limit"] = (
            result[delta] + sign * T95 * result[delta + "_std"] / 2
        )
        margin = gate["loss"] if k == "loss" else 100 * gate["accuracy"]
        result[k + "_margin"] = margin
        result[k + "_pass"] = sign * result[delta + "_limit"] < margin
    result["passes"] = result["loss_pass"] and result["accuracy_pp_pass"]
    return result


def verify(records):
    study.match(records)
    if (
        len({r["board_hash"] for r in records}) != 2
        or len({r["shard"] for r in records}) != 2
    ):
        raise ValueError("Expected two boards")
    for shard in (0, 1):
        if len({r["board_hash"] for r in records if r["shard"] == shard}) != 1:
            raise ValueError("Mixed boards in one shard")
    if any(r["optim_recipe"] != records[0]["optim_recipe"] for r in records):
        raise ValueError("Mismatched optimizer")


def report(root):
    controls, gate = study.controls(root)
    runs = list(controls)
    pairs = []
    summaries = []
    curves = []
    for mode in study.POLICIES[1:]:
        rows = []
        for mx in controls:
            seed = mx["seed"]
            nv = study.load(root, mode, seed)
            runs.append(nv)
            trajectory, stats = paired(mx, nv)
            rows.append({"policy": mode, "seed": seed, **stats})
            curves.extend(
                {"policy": mode, "seed": seed, **point} for point in trajectory
            )
        pairs.extend(rows)
        summaries.append(summarize(rows, gate))
    verify(runs)
    write(root, "pairs", pairs)
    write(root, "summary", summaries)
    write(root, "trajectory", curves)
    for row in summaries:
        print(
            row["policy"],
            {
                k: round(row[k], 6)
                for k in (
                    "mx_loss",
                    "nv_loss",
                    "delta_loss",
                    "delta_accuracy_pp",
                    "late_delta_loss",
                    "delta_common_loss",
                    "speedup",
                )
            },
            row["passes"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    with (
        patch.dict(study.MODELS, {study.NAME: study.SPEC}),
        patch.dict(study.COUNTS, {study.NAME: (study.PARAMS, study.PARAMS)}),
    ):
        report(args.root)
