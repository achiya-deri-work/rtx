"""Audit sparse normalization controls and build an offline report as runs finish."""

import argparse
import csv
import io
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, median, stdev

from .report_eden_training import compare
from .run_sparse_stabilization import ARMS, SEEDS, VARIANTS, result

OPTIMIZERS = ("AdamW", "Muon+AdamW")
TOTAL = len(OPTIMIZERS) * len(ARMS) * len(VARIANTS) * len(SEEDS)


def validate(study, optimizer, variant, arm, seed):
    expected = {
        "optimizer": optimizer,
        "seed": seed,
        "steps": 600,
        "batch": 16,
        "seq": 512,
        "stack": True,
        "width": 768,
        "prenorm": variant.split("-")[0],
        "sink": variant == "rms-sink",
        "qk_norm": variant != "rms-noqk",
        "projections": arm,
        "mlp": {"fixed": "eden", "mx": "mx", "bf16": "bf16"}[arm] + "_sparse_situ",
    }
    for k, v in expected.items():
        if study[k] != v:
            raise ValueError(f"Wrong {k} in {optimizer} {variant} {arm} {seed}")
    recipe = study["optim_recipe"]
    if (recipe["lr"], recipe["weight_decay"], recipe["betas"], recipe["clip"]) != (
        3e-4,
        0.1,
        [0.9, 0.95],
        1.0,
    ) or bool(recipe["muon"]) != (optimizer == OPTIMIZERS[1]):
        raise ValueError("Wrong optimizer recipe")
    if [
        study["experts"][k]
        for k in ("count", "hidden", "shared", "top_k", "capacity", "pool")
    ] != [32, 128, 768, 4, 1024, 8192]:
        raise ValueError("Wrong expert shape")
    rows = study["records"]
    if (
        not rows
        or len(rows) > 7
        or [r["step"] for r in rows] != list(range(0, 100 * len(rows), 100))
    ):
        raise ValueError("Broken training trajectory")
    for r in rows:
        for mode in ("native", "common"):
            if not math.isfinite(r[mode]["loss"]) or not 0 <= r[mode]["accuracy"] <= 1:
                raise ValueError("Invalid validation")
        if r["step"] and (
            not all(
                math.isfinite(r[k])
                for k in ("train_loss", "grad_norm_mean", "grad_norm_max")
            )
            or not 0 <= r["clipped"] <= 100
        ):
            raise ValueError("Invalid training")
        if r["step"] >= 200 and not (
            0 < r["tokens_per_second"] < math.inf and r["peak_allocated"] > 0
        ):
            raise ValueError("Invalid timing")
    if rows[-1]["step"] == 600:
        for name in ("qkv_range", "out_range"):
            if rows[-1][name]["elements"] != 16 * 8192 * 6 * 768:
                raise ValueError("Incomplete range probe")


def audit(root):
    runs = {}
    identities = {}

    def same(key, value):
        if identities.setdefault(key, value) != value:
            raise ValueError(f"Unmatched {key}")

    for i, opt in enumerate(OPTIMIZERS):
        for variant in VARIANTS:
            for seed in SEEDS:
                for arm in ARMS:
                    path = result(root, i, variant, arm, seed)
                    if not path.exists():
                        continue
                    r = json.loads(path.read_text())
                    validate(r, opt, variant, arm, seed)
                    if r["validation_hash"] == r["train_hash"]:
                        raise ValueError("Identical splits")
                    for field in (
                        "train_hash",
                        "validation_hash",
                        "tokens_hash",
                        "torch",
                        "device",
                        "experts",
                    ):
                        same(field, r[field])
                    same(("optimizer", opt), r["optim_recipe"])
                    same(
                        ("initialization", variant, seed),
                        (r["init_hash"], r["params"], r["records"][0]["common"]),
                    )
                    runs[opt, variant, seed, arm] = r
    for variant in VARIANTS:
        hashes = [
            identities["initialization", variant, s][0]
            for s in SEEDS
            if ("initialization", variant, s) in identities
        ]
        if len(set(hashes)) != len(hashes):
            raise ValueError("Duplicate seed initialization")
    return runs


def metrics(r):
    data = r["records"][1:]
    final = data[-1]
    return {
        "loss": final["native"]["loss"],
        "accuracy_pct": 100 * final["native"]["accuracy"],
        "common_loss": final["common"]["loss"],
        "common_accuracy_pct": 100 * final["common"]["accuracy"],
        "clip_pct": sum(x["clipped"] for x in data) / 6,
        "max_grad": max(x["grad_norm_max"] for x in data),
        "train_loss": final["train_loss"],
        "peak_gib": max(x["peak_allocated"] for x in data[1:]) / 2**30,
        "ktps": median(x["tokens_per_second"] for x in data[1:]) / 1000,
        "input_max": max(final[k]["amax"] for k in ("qkv_range", "out_range")),
        "over14": sum(final[k]["over14"] for k in ("qkv_range", "out_range")),
    }


def summarize(runs):
    done = {key: r for key, r in runs.items() if r["records"][-1]["step"] == 600}
    matched = []
    summary = []
    for opt in OPTIMIZERS:
        for variant in VARIANTS:
            pairs = []
            for seed in SEEDS:
                keys = [(opt, v, seed, a) for v in ("rms", variant) for a in ARMS]
                if not all(k in done for k in keys):
                    continue
                bf, mx, nv = [done[k] for k in keys[3:]]
                compare(bf, mx)
                compare(mx, nv)
                row = {"optimizer": opt, "variant": variant, "seed": seed}
                for arm, r in zip(ARMS, (bf, mx, nv), strict=True):
                    row.update({f"{arm}_{k}": v for k, v in metrics(r).items()})
                for ref in ("mx", "bf16"):
                    for k in ("loss", "accuracy_pct", "common_loss"):
                        gap = row["fixed_" + k] - row[ref + "_" + k]
                        rms_gap = (
                            metrics(done[opt, "rms", seed, "fixed"])[k]
                            - metrics(done[opt, "rms", seed, ref])[k]
                        )
                        row[f"gap_{ref}_{k}"] = gap
                        row[f"interaction_{ref}_{k}"] = gap - rms_gap
                pairs.append(row)
            matched.extend(pairs)
            if len(pairs) == len(SEEDS):
                stats = {"optimizer": opt, "variant": variant}
                for field in pairs[0]:
                    if field in ("optimizer", "variant", "seed"):
                        continue
                    values = [r[field] for r in pairs]
                    stats[field] = mean(values)
                    if field.startswith(("gap_", "interaction_")):
                        stats[field + "_sd"] = stdev(values)
                        stats[field + "_negative"] = sum(x < 0 for x in values)
                summary.append(stats)
    return done, matched, summary


def atomic(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def report(root):
    runs = audit(root)
    done, matched, summary = summarize(runs)
    for name, rows in (("matched", matched), ("summary", summary)):
        if rows:
            buf = io.StringIO()
            writer = csv.DictWriter(buf, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            atomic(root / (name + ".csv"), buf.getvalue())
    data = {
        "updated": datetime.now(UTC).isoformat(timespec="seconds"),
        "total": TOTAL,
        "done": len(done),
        "optimizers": OPTIMIZERS,
        "variants": list(VARIANTS),
        "summary": summary,
        "pairs": matched,
        "curves": [
            {"opt": o, "variant": v, "seed": s, "arm": a, "records": r["records"]}
            for (o, v, s, a), r in runs.items()
        ],
    }
    template = Path(__file__).with_suffix(".html").read_text()
    atomic(
        root / "index.html",
        template.replace(
            "__DATA__", json.dumps(data, allow_nan=False, separators=(",", ":"))
        ),
    )
    return len(done), sum(len(r["records"]) for r in runs.values())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--follow", action="store_true")
    args = p.parse_args()
    last = -1
    while True:
        count, progress = report(args.root)
        if progress != last:
            changed = time.monotonic()
            last = progress
            print(f"{count}/{TOTAL} complete, {progress} evaluations", flush=True)
        if count == TOTAL or not args.follow:
            break
        if time.monotonic() - changed > 900:
            raise TimeoutError("No new results for 15 minutes")
        time.sleep(20)
