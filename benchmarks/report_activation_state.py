"""Validate paired evidence and export summaries of the saved-activation experiments."""
import argparse
import gzip
import json
import math
from pathlib import Path
import statistics

import numpy as np


def describe(rows):
    def stats(kind, group, metric):
        return [row[kind][group][metric] for row in rows]

    return {group: dict(gradient_relative=statistics.median(stats("gradient", group, "relative")),
                        update_relative=statistics.median(stats("update", group, "relative")),
                        update_p95=np.percentile(stats("update", group, "relative"), 95),
                        update_cosine=statistics.median(stats("update", group, "cosine")))
            for group in rows[0]["update"]}


def summarize(records):
    result = {"checkpoint": {}, "training": {}, "matched_gate": {}}
    for task in ("bidi", "causal"):
        data = records["det_" + task]
        rows, meta = data["rows"], data["meta"]
        if (len(rows) != 32 or [row["offset"] for row in rows] != meta["offsets"]
                or len({row["sha256"] for row in rows}) != len(rows)):
            raise ValueError("Incomplete or repeated checkpoint probes")
        for row in rows:
            if any(row["bf16_repeat"][k]["all"]["error_l2"] != 0 for k in ("gradient", "update")):
                raise ValueError("Unstable BF16 control")
            if (row["bf16"]["bits"] != row["gelu_saved"]["bits"]
                    or row["square_dense_vjp"]["bits"] != row["square"]["bits"]):
                raise ValueError("Unmatched forward")
        summary = {m: describe([row[m] for row in rows])
                   for m in ("row", "square", "square_dense_vjp", "gelu_saved", "gelu_both")}
        summary["backward_only"] = describe([row["square"]["backward_only"] for row in rows])
        summary["targets"] = sum(row["targets"] for row in rows)
        summary["range"] = records["range_" + task]
        result["checkpoint"][task] = summary

    runs = [records[k] for k in sorted(records) if k.startswith("train_")]
    result["seeds"] = [r["seed"] for r in runs]
    common = ("tokens", "steps", "lr", "layers", "bound", "val_start", "corpus_sha256", "source")
    for run in runs:
        trials = run["trials"]
        if any(run[k] != runs[0][k] for k in common) or len(trials) != 9:
            raise ValueError("Different training configs or incomplete run")
        if any(len({t[k] for t in trials}) != 1 for k in ("stream", "initial", "parameters")):
            raise ValueError("Training streams or initializations differ")
        for t in trials:
            if len(t["history"]) != run["steps"] or not np.isfinite(t["history"]).all():
                raise ValueError("Invalid training history")
            for k in ("common", "native"):
                rows = t[k]["batches"]
                if [b[1] for b in rows] != [b[1] for b in runs[0]["trials"][0]["common"]["batches"]]:
                    raise ValueError("Different validation denominators")
                bits = sum(b[0] for b in rows)/sum(b[1] for b in rows)/math.log(2)
                if not math.isclose(bits, t[k]["bits"]):
                    raise ValueError("Incorrect validation report")
    for activation in ("silu", "situ", "gelu"):
        choices = ["bf16", "square", "square_dense_vjp"] if activation == "gelu" else ["bf16", "saved", "both"]
        arms = [{(t["mode"] if activation == "gelu" else t["storage"]): t
                 for t in run["trials"] if t["activation"] == activation} for run in runs]
        training = {}
        for choice in choices:
            values = {}
            for key in ("common", "native"):
                bits = [r[choice][key]["bits"] for r in arms]
                diffs = [v - r["bf16"][key]["bits"] for v, r in zip(bits, arms)]
                values[key] = dict(mean=statistics.mean(bits), delta=statistics.mean(diffs), by_seed=diffs)
            training[choice] = values
        result["training"][activation] = training
        if activation != "gelu":
            probes = [v for r in arms for v in r["bf16"]["probes"]]
            if len(probes) != 16 * len(runs) or any(v["bf16"]["bits"] != v["saved"]["bits"] for v in probes):
                raise ValueError("Invalid matched gate probes")
            result["matched_gate"][activation] = {m: describe([v[m] for v in probes]) for m in ("both", "saved")}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="Run directory or compressed records.json.gz")
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    if args.source.is_dir():
        names = ["det_bidi", "det_causal", "range_bidi", "range_causal"]
        names += [f"train_{seed}" for seed in range(841, 845)]
        records = {n: json.loads((args.source / f"{n}.json").read_text()) for n in names}
    else:
        records = json.loads(gzip.decompress(args.source.read_bytes()))
    summary = summarize(records)
    args.destination.mkdir(parents=True, exist_ok=True)
    if args.source.is_dir():
        raw = json.dumps(records, separators=(",", ":"), allow_nan=False).encode()
        (args.destination / "records.json.gz").write_bytes(gzip.compress(raw, mtime=0))
    (args.destination / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
