"""Compare full SiTU weight-gradient trajectories with the matched NVFP4 control."""

import json
from math import isfinite

from . import report_tail_precision as audit
from . import tail_situ_dw as worker
from .report_nvfp4_tail import write
from .report_tail_head_muon import aggregate_effects
from .report_tail_split import group_means

s, study = worker.s, worker.study


def report(dest=worker.DEST):
    margins = worker.h.tail_margins.check(study.ROOT)
    scores = []
    effects = []
    windows = []
    limits = []
    for seed in study.SEEDS:
        nv = s.first.policy.control(study.ROOT, "pre", seed)
        mx = s.first.policy.control(study.ROOT, "mx", seed)
        study.match(mx, nv)
        candidate = json.loads((dest / f"{seed}.json").read_text())
        worker.validate(candidate, nv)
        arms = {"mx": mx, "nv": nv, "dw": candidate}
        if len({v["final"] for v in arms.values()}) != 3:
            raise ValueError("Unexpected identical final weights")
        for name, r in arms.items():
            for v in r["records"][1:]:
                if not (
                    0 < v["grad_norm"] <= v["max_norm"]
                    and 0 <= v["clip_rate"] <= 1
                    and all(
                        isfinite(v[k][m])
                        for k in ("common", "native")
                        for m in ("loss", "accuracy")
                    )
                ):
                    raise ValueError("Invalid scores or gradients")
            vals = audit.scores(r)
            for k in ("wall_s", "steady_tps"):
                del vals[k]
            scores.append({"seed": seed, "arm": name, **vals})
        for n in range(500, 3001, 100):
            data = {k: audit.window(r, n) for k, r in arms.items()}
            for name, r in data.items():
                windows.append({"seed": seed, "step": n, "arm": name, **r})
            for key in data["nv"]:
                a, b, c = (data[k][key] for k in ("mx", "nv", "dw"))
                effects.append(
                    {
                        "seed": seed,
                        "step": n,
                        "metric": key,
                        "change": c - b,
                        "nv_gap": b - a,
                        "dw_gap": c - a,
                    }
                )
    for arm in ("nv", "dw"):
        rows = []
        for seed in study.SEEDS:
            vals = {r["arm"]: r for r in scores if r["seed"] == seed}
            rows.append(
                {
                    k: vals[arm][k] - vals["mx"][k]
                    for k in ("native_loss", "native_accuracy")
                }
            )
        limits.append({"arm": arm, **audit.bounds(rows, margins)})
    summary = list(group_means(scores, ["arm"], list(scores[0])[2:]))
    for name, rows in (
        ("summary", summary),
        ("windows", windows),
        ("seeds", scores),
        ("bounds", limits),
        ("effects", effects),
        ("means", list(aggregate_effects(effects))),
    ):
        write(dest / (name + ".csv"), rows)
    for r in summary:
        print(
            r["arm"],
            r["late_native_loss"],
            r["late_common_loss"],
            r["late_native_accuracy"],
        )


if __name__ == "__main__":
    report()
