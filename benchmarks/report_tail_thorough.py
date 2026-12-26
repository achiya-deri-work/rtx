"""Recompute the bounded search and full-step summaries from the saved trials."""

import csv
import json
from pathlib import Path
from statistics import median

from . import compare_tail_thorough as paired
from . import profile_tail_thorough as frozen

ROOT = frozen.study.full.report.ROOT / "thorough"


def timings(case, path, ref, plans, hashes):
    row = json.loads(path.read_text())
    pair = path.parent.name == "paired"
    a, b = ("prior", "tuned") if pair else ("mx", "nv")
    groups = [{"mx": g[a], "nv": g[b], "order": g["order"]} for g in row["groups"]]
    summary = frozen.perf.summarize(groups, ref["setup"]["batch"] * 512)
    if pair:
        summary.pop("all_pass")
        summary[a] = summary.pop("mx")
        summary[b] = summary.pop("nv")
    if (
        row["control"] != frozen.digest(ROOT.parent / (case + ".json"))
        or row["summary"] != summary
        or row["trials"] != hashes
        or row["tokens"] != ref["tokens"]
        or row["board"] != ref["board"]
        or row["search"] != frozen.tuning.source()
        or row["harness"] != frozen.digest(Path(frozen.__file__))
        or (not pair and row["frozen"] != plans)
        or (pair and row["driver"] != frozen.digest(Path(paired.__file__)))
    ):
        raise ValueError(("Changed record", path))
    for label, r in row["models"].items():
        control = ref["models"][row["setup"]["precision"] if pair else label]
        c = r["compiler"]
        if (
            r["init"] != control["init"]
            or r["rng"] != control["rng"]
            or not c["same_rng"]
            or len(r["scores"]) != 53
            or c["grad_cosine"] <= 0.995
            or c["grad_relative_l2"] >= 0.1
        ):
            raise ValueError(("Invalid trajectory", path))
    if pair:
        mode = row["setup"]["precision"]
        for label, folder in [("prior", ROOT.parent / "situ_norm"), ("tuned", ROOT)]:
            capture = folder / "model" / (case + ".json")
            if (
                label == "prior"
                and not capture.exists()
                and ref["setup"]["optimizer"] == "adamw"
            ):
                continue
            expected = json.loads(capture.read_text())["models"][mode]
            if any(
                row["models"][label][k] != expected[k]
                for k in ("scores", "rng", "init", "end", "plans")
            ):
                raise ValueError(("Failed to reproduce capture", path, label))
    if path.parent.name == "lt":
        prior = ROOT / "model" / path.name
        control = json.loads(prior.read_text())
        if (
            row["solver_reference"] != frozen.digest(prior)
            or row["solver_sources"]
            != [
                frozen.digest(Path(frozen.lt.__file__)),
                frozen.digest(Path(frozen.lt.__file__).with_name("sparse_muon_lt.py")),
            ]
            or len(row["solver"]) != 4
            or any(
                s["selected"]
                and (s["diffs"] != [0] * 10 or s["ms"][1] >= s["ms"][0] * 0.985)
                for s in row["solver"]
            )
            or any(
                r[k] != control["models"][mode][k]
                for mode, r in row["models"].items()
                for k in ("init", "scores", "rng", "end")
            )
        ):
            raise ValueError(("Changed solver trajectory", path))
    return {
        "case": case,
        "test": path.parent.name,
        "a": a,
        "b": b,
        "precision": row["setup"].get("precision", "both"),
        "ratio": summary["speed"],
        "min_group": min(summary["ratios"]),
        **{
            f"{side}_{k}": summary[label][k]
            for label, side in ((a, "a"), (b, "b"))
            for k in ("ms", "p95", "p99", "tps")
        },
    }


def run():
    choices, steps = [], []
    for trials in sorted((ROOT / "trials").iterdir()):
        case = trials.name
        ref, plans, hashes = frozen.load(ROOT.parent / (case + ".json"), trials)
        for name in hashes:
            rec = json.loads((trials / name).read_text())
            rows = rec["rows"]
            choice = rows[rec["choice"]]
            diffs = {k: v for k, v in choice["plan"].items() if v != rows[0]["plan"][k]}
            choices.append(
                {
                    "case": case,
                    "role": Path(name).stem,
                    "trials": len(rows),
                    "valid": sum("ratio" in r for r in rows),
                    "elapsed_s": rec["elapsed"],
                    "choice": rec["choice"],
                    "ratio": median(choice["confirmed"]),
                    "wins": sum(t > 1 for t in choice["confirmed"]),
                    "max_rel_l2": max(choice["errors"] + choice["fresh_errors"]),
                    "changed": json.dumps(diffs, sort_keys=True),
                }
            )
        files = [ROOT / "model" / (case + ".json")]
        if ref["setup"]["optimizer"] == "muon":
            files.append(ROOT / "lt" / (case + ".json"))
        files.extend(sorted((ROOT / "paired").glob(case + "-*.json")))
        steps.extend(timings(case, f, ref, plans, hashes) for f in files)
    for name, rows in (("choices", choices), ("steps", steps)):
        with (ROOT / (name + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    with frozen.perf.batch.mixed.experiment():
        run()
