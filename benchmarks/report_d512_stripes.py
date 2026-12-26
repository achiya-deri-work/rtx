"""Recompute phase and complete training gates for the 32K QKV schedule."""

import json
from statistics import median

from . import train_d512_stripes as train
from .report_tail_learning import write

check = train.check
root = check.root


def run():
    ref, plans, choice = train.verified()
    rows = []
    for name in ("k256", "screen", "transfer"):
        row = json.loads((root / (name + ".json")).read_text())
        result = check.report.verify(
            row.get("result", row), "qkv", 32768, name == "transfer"
        )
        rows.append({"trial": name, **result})
    screen = json.loads((root / "screen.json").read_text())
    schedules = [
        {
            "width": v["width"],
            "tile": v["plan"]["f"],
            "median_us": median(v["samples_us"]),
        }
        for v in screen["rows"]
    ]
    prior, control = train.training.control("d512-m32-0")
    plans = control["frozen"]
    plans["nv"]["qkv"] = choice["plan"]
    path = root / "lt" / prior.name
    r = json.loads(path.read_text())
    if (
        r["driver"] != train.audit.source(train)
        or r["transfer"] != check.digest(root / "transfer.json")
        or r["control_graph"] != check.digest(prior)
        or r["setup"]["stripe"] != choice["width"]
        or any(
            r["setup"][k] != control["setup"][k]
            for k in (
                "rotary_pack",
                "token_panel",
                "embedding",
                "optimizer",
                "compile",
                "seed",
            )
        )
        or any(
            r[k] != control[k]
            for k in ("selection", "panel_driver", "prior", "trials", "tokens", "board")
        )
    ):
        raise ValueError("Invalid full update")
    step = check.report.timings(prior.stem, path, ref, plans, control["trials"])
    step["same_solver"] = train.audit.algorithms(r) == train.audit.algorithms(control)
    step["passed"] = step["min_group"] >= 1.30
    write(root / "directions.csv", rows)
    write(root / "schedules.csv", schedules)
    write(root / "step.csv", [step])
    print(step)


if __name__ == "__main__":
    run()
