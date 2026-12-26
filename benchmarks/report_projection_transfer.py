"""Validate D512 transfer runs before computing paired fixed-token comparisons."""

import argparse
import json
from pathlib import Path

from . import direct_scale_duration as study
from . import save_projection_states as saved
from .report_direct_scale_duration import summarize
from .report_eden_duration import paired
from .report_eden_matrix import write

GATE = (
    Path(__file__).resolve().parents[1]
    / "docs/nvfp4_goal/projection_direct/duration/margins.json"
)


def report(root):
    runs = []
    rows = []
    summaries = []
    gate = json.loads(GATE.read_text())
    for seed in study.SEEDS:
        for mode in ("mx", "base", "near1"):
            label = "mx" if mode == "mx" else "base"
            run = json.loads(study.path(root / mode, label, seed).read_text())
            if (
                run["strategy"],
                run["seed"],
                run["steps"],
                run["warmup"],
                run["replays"],
            ) != (mode, seed, study.STEPS, 8, study.STEPS - 8):
                raise ValueError("Incorrect schedule or policy")
            if (
                not run["qk_norm"]
                or run["prenorm"] != "rms"
                or run["optimizer"] != "Muon+AdamW"
            ):
                raise ValueError("Unexpected model recipe")
            runs.append(run)
            if mode == "mx":
                mx = run
            else:
                if mx["rng_hash"] != run["rng_hash"]:
                    raise ValueError("Mismatched random stream")
                _, stats = paired(mx, run)
                rows.append({"policy": mode, "seed": seed, **stats})
    study.match(runs)
    if any(gate[name] != runs[0][name + "_hash"] for name in ("train", "validation")):
        raise ValueError("Different data from the frozen quality study")
    for k in ("digest", "board_hash", "recipe_id", "train_script", "optim_recipe"):
        if any(r[k] != runs[0][k] for r in runs):
            raise ValueError("Mixed " + k)
    for mode in ("base", "near1"):
        summary = summarize([r for r in rows if r["policy"] == mode], gate)
        summaries.append(summary)
        print(
            mode,
            {
                k: summary[k]
                for k in (
                    "mx_loss",
                    "nv_loss",
                    "mx_accuracy_pp",
                    "nv_accuracy_pp",
                    "delta_loss",
                    "late_delta_loss",
                    "delta_common_loss",
                    "delta_loss_limit",
                    "delta_accuracy_pp_limit",
                    "passes",
                )
            },
        )
    write(root, "pairs", rows)
    write(root, "summary", summaries)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    with saved.recipe():
        report(p.parse_args().root)
