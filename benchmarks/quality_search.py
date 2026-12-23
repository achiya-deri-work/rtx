"""Explicit research loader for the benchmark artifacts."""

import json

from rtx.autotune._opening_plan import coupled, distance, plan

__all__ = ["coupled", "distance", "install"]


def install(tuner, root):
    report = plan(
        tuner,
        json.loads((root / "quality_model.json").read_text()),
        json.loads((root / "rules.json").read_text()),
    )
    tuner.coverage_proposals = list(tuner.coverage_proposals)
    return report
