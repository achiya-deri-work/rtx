"""Collect matched quality studies. No GPU or sklearn dependency."""

import argparse
import gzip
import hashlib
import itertools
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

from .quality_panel import BOARDS, BUDGET, family
from .quality_regret import summary
from .quality_replay import result, shortlist
from .search_learning import write

FILES = (
    "plan.json",
    "quality_model.json",
    "rules.json",
    "training.json",
    "regret.json",
)


def freeze(root, archive):
    assets = {name: json.loads((root / name).read_text()) for name in FILES}
    data = json.dumps(
        {"schema": 1, "deployment_enabled": False, "assets": assets},
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    archive.write_bytes(gzip.compress(data, mtime=0))


def unpack(root, archive):
    d = json.loads(gzip.decompress(archive.read_bytes()))
    if d["schema"] != 1 or d["deployment_enabled"] is not False:
        raise ValueError("expected research artifact")
    root.mkdir(parents=True, exist_ok=False)
    for name in FILES:
        write(root / name, d["assets"][name])


def read(root, model, arm):
    return json.loads((root / f"{model}-{arm}" / "result.json").read_text())


def collect(root):
    rows = []
    for board, models in enumerate(BOARDS):
        for model in models:
            f = family(model)
            runs = [read(root, model, arm) for arm in ("current", "quality")]
            if runs[0]["model"] != model or runs[0]["family"] != f:
                raise ValueError("unexpected architecture or family")
            choices = shortlist(runs, BUDGET[f])
            replay = read(root, model, "compare")
            picks = {k: v["cid"] for k, v in choices.items()}
            if replay["picks"] != picks or replay["seconds"] != BUDGET[f]:
                raise ValueError("replay used different schedules or budget")
            comparison = result(picks, replay["blocks"])
            plan = runs[1]["quality_plan"]
            metrics = {}
            for r in runs:
                arm = r["arm"]
                records = r["records"]
                if any(x["at"] > y["at"] for x, y in itertools.pairwise(records)):
                    raise ValueError("observation timestamps are not monotone")
                if any(x["direct_screen"] for x in records):
                    raise ValueError("unexpected direct timing")
                by_time = [x for x in records if x["at"] <= BUDGET[f]]
                pick = choices[arm + "_budget"]
                metrics[arm] = {
                    "at_cutoff": len(by_time),
                    "eligible": sum(x["eligible"] for x in by_time),
                    "picked": pick["cid"],
                    "picked_at": pick["at"],
                    "selected_by": pick["probe"] or pick["strategy"],
                    "rule": pick.get("rule"),
                    "deep": choices[arm + "_deep"]["cid"],
                    "wall_s": r["wall_s"],
                    "status": Counter(x["status"] for x in records),
                    "observations": [
                        {
                            k: x[k]
                            for k in ("cid", "at", "ms", "eligible", "screen_only")
                        }
                        for x in records
                    ],
                }
            rows.append(
                {
                    "model": model,
                    "panel_group": board,
                    "family": f,
                    "seconds": BUDGET[f],
                    "workload": runs[0]["context"]["workload"],
                    "env": runs[0]["env"],
                    "settings": {
                        k: runs[0][k]
                        for k in (
                            "seed",
                            "fixed_trials",
                            "workers",
                            "depth",
                            "preview",
                            "auto_workers",
                        )
                    },
                    "metrics": metrics,
                    "plan": plan,
                    "replay": comparison,
                    "configs": {v["cid"]: v["config"] for v in choices.values()},
                    "blocks": replay["blocks"],
                    "measurements": sum(map(len, replay["blocks"])),
                }
            )

    def aggregate(items):
        stable = [r["replay"] for r in items if "ratio" in r["replay"]]
        ratios = [s["ratio"] for s in stable]
        return {
            "count": len(items),
            "stable": len(stable),
            "measurements": sum(r["measurements"] for r in items),
            "by_cutoff": {
                arm: {
                    key: sum(r["metrics"][arm][key] for r in items)
                    for key in ("at_cutoff", "eligible")
                }
                for arm in ("current", "quality")
            },
            "decisions": Counter(r["replay"]["decision"] for r in items),
            "median_ratio": median(ratios) if ratios else None,
            "geomean_ratio": math.exp(sum(map(math.log, ratios)) / len(ratios))
            if ratios
            else None,
            "regret": {
                a: summary([r["regret"][a] for r in stable])
                for a in (
                    "current_budget",
                    "quality_budget",
                    "current_deep",
                    "quality_deep",
                )
            },
        }

    return {
        "total": aggregate(rows),
        "families": {
            f: aggregate([r for r in rows if r["family"] == f]) for f in BUDGET
        },
        "hashes": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in FILES
        },
        "rows": sorted(rows, key=lambda r: r["model"]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "unpack", "collect"))
    p.add_argument("root", type=Path)
    p.add_argument("path", type=Path)
    args = p.parse_args()
    if args.command == "collect":
        write(args.path, collect(args.root))
    elif args.command == "freeze":
        freeze(args.root, args.path)
    else:
        unpack(args.root, args.path)


if __name__ == "__main__":
    main()
