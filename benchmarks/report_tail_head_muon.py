"""Paired learning differences and post-training update sensitivity for head-wise QKV."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import mean, pstdev, stdev

from . import report_tail_precision as audit
from . import tail_head_muon as h
from . import tail_head_reference as reference
from . import view_tail_head_muon
from .report_nvfp4_tail import write
from .report_tail_split import group_means

study = h.study
T975_DF3 = 3.182446305


def load(root, seed, with_reference=False):
    trials = {"mx": study.read(root, "mx", seed)}
    with h.d.experiment():
        for arm, suffix in zip(h.ARMS, ("mx", "nv"), strict=True):
            ref = study.read(root, arm, seed)
            r = json.loads(h.path(root, arm, seed).read_text())
            h.check(r, ref)
            study.match(r, trials["mx"])
            trials["whole_" + suffix] = ref
            trials["head_" + suffix] = r
    if len({r["final"] for r in trials.values()}) != 5:
        raise ValueError("Duplicate weights")
    if len({r["rng"] for name, r in trials.items() if name != "mx"}) != 1:
        raise ValueError("Unaligned SiTU stream")
    if with_reference:
        trials["head_full_mx"] = reference.load(root, seed)
        if len({r["final"] for r in trials.values()}) != 6:
            raise ValueError("Duplicate head-wise reference")
    for r in trials.values():
        for t in r["records"][1:]:
            if not (
                0 < t["grad_norm"] <= t["max_norm"]
                and 0 <= t["clip_rate"] <= 1
                and all(
                    isfinite(t[k][m])
                    for k in ("native", "common")
                    for m in ("loss", "accuracy")
                )
            ):
                raise ValueError("Invalid trajectory")
    return trials


def contrast(v):
    if not all(map(isfinite, v.values())):
        raise ValueError("Nonfinite score")
    whole = v["whole_nv"] - v["whole_mx"]
    head = v["head_nv"] - v["head_mx"]
    result = {
        "split_mx": v["head_mx"] - v["whole_mx"],
        "split_nv": v["head_nv"] - v["whole_nv"],
        "whole_gap": whole,
        "head_gap": head,
        "interaction": head - whole,
    }
    if "head_full_mx" in v:
        a = v["whole_nv"] - v["mx"]
        b = v["head_nv"] - v["head_full_mx"]
        result.update(
            split_full_mx=v["head_full_mx"] - v["mx"],
            whole_full_gap=a,
            head_full_gap=b,
            full_interaction=b - a,
        )
    return result


def aggregate_effects(rows):
    groups = {}
    for r in rows:
        key = r["step"], r["metric"]
        groups.setdefault(key, []).append(r)
    for (step, metric), values in groups.items():
        if sorted(r["seed"] for r in values) != list(study.SEEDS):
            raise ValueError("Expected four different seeds")
        for name in values[0]:
            if name in ("step", "metric", "seed"):
                continue
            xs = [r[name] for r in values]
            avg, sd = mean(xs), stdev(xs)
            half = T975_DF3 * sd / 2
            yield {
                "step": step,
                "metric": metric,
                "contrast": name,
                "delta": avg,
                "sd": sd,
                "lo": avg - half,
                "hi": avg + half,
                "lower": sum(x < 0 for x in xs),
            }


def per_block(rows):
    for i in range(0, len(rows), 8):
        heads = rows[i : i + 8]
        first = heads[0]
        if [r["head"] for r in heads] != list(range(8)) or any(
            (r["block"], r["part"]) != (first["block"], first["part"]) for r in heads
        ):
            raise ValueError("Incomplete head block")
        vals = {}
        for k in first:
            if k in ("head", "block", "part"):
                continue
            x = [r[k] for r in heads]
            if not all(map(isfinite, x)):
                raise ValueError("Nonfinite update metric")
            vals[k] = mean(x)
            if k == "moment_norm" or k.endswith("_rms"):
                vals[k + "_cv"] = pstdev(x) / mean(x)
        yield dict(block=first["block"], part=first["part"], **vals)


def sensitivity(blocks):
    for name in sorted({b["arm"] for b in blocks}):
        data = [b for b in blocks if b["arm"] == name]
        metrics = list(data[0])[4:]
        for label, indices in (
            ("all", range(1, 17)),
            ("first", [1]),
            ("rest", range(2, 17)),
            ("last", [16]),
        ):
            group = [b for b in data if b["block"] in indices]
            if len(group) != 12 * len(indices):
                raise ValueError("Expected three projections per seed and layer")
            yield {
                "arm": name,
                "layers": label,
                "count": len(group),
                "lower_nv": sum(
                    b["head_nv_error"] < b["whole_nv_error"] for b in group
                ),
                **{k: mean(b[k] for b in group) for k in metrics},
            }


def report(root, with_reference=False):
    margins = h.tail_margins.check(root)
    dest = root / h.DEST
    seeds = []
    windows = []
    effects = []
    blocks = []
    alt = []
    for seed in study.SEEDS:
        runs = load(root, seed, with_reference)
        for name, r in runs.items():
            scores = audit.scores(r)
            for k in ("steady_tps", "wall_s"):
                del scores[k]
            seeds.append(dict(seed=seed, arm=name, **scores))
            if name.startswith("head_"):
                for z in per_block(r["diagnostic"]["rows"]):
                    target = alt if name == "head_full_mx" else blocks
                    target.append(dict(seed=seed, arm=name, **z))
        for step in range(500, 3001, 100):
            w = {a: audit.window(r, step) for a, r in runs.items()}
            for a, x in w.items():
                windows.append(dict(seed=seed, step=step, arm=a, **x))
            for metric in w["mx"]:
                v = {a: x[metric] for a, x in w.items()}
                effects.append(dict(seed=seed, step=step, metric=metric, **contrast(v)))
    summary = list(group_means(seeds, ["arm"], list(seeds[0])[2:]))
    for r in summary:
        if r["arm"] != "mx":
            delta = []
            for seed in study.SEEDS:
                data = {x["arm"]: x for x in seeds if x["seed"] == seed}
                delta.append(
                    {
                        k: data[r["arm"]][k] - data["mx"][k]
                        for k in ("native_loss", "native_accuracy")
                    }
                )
            r.update(audit.bounds(delta, margins))
        else:
            r.update(
                dict.fromkeys(
                    ("upper_loss", "lower_accuracy", "pass_loss", "pass_accuracy")
                )
            )
        print(
            r["arm"],
            r["late_native_loss"],
            r["late_common_loss"],
            r["pass_loss"],
            r["pass_accuracy"],
        )
    metrics = list(blocks[0])[4:]
    by_seed = list(group_means(blocks, ["seed", "arm", "part"], metrics))
    if len(by_seed) != 24 or len(blocks) != 384:
        raise ValueError("Incomplete diagnostic")
    if with_reference:
        if len(alt) != 192:
            raise ValueError("Incomplete reference")
        write(dest / "hybrid_blocks.csv", alt)
        write(dest / "hybrid_sensitivity.csv", list(sensitivity(alt)))
        write(dest / "hybrid.csv", list(group_means(alt, ["part"], list(alt[0])[4:])))
        paired = []
        for arm in ("head_mx", "head_nv"):
            diffs = []
            for seed in study.SEEDS:
                data = {r["arm"]: r for r in seeds if r["seed"] == seed}
                diffs.append(
                    {
                        k: data[arm][k] - data["head_full_mx"][k]
                        for k in ("native_loss", "native_accuracy")
                    }
                )
            paired.append({"arm": arm, **audit.bounds(diffs, margins)})
        write(dest / "head_bounds.csv", paired)
    for name, data in (
        ("seeds", seeds),
        ("summary", summary),
        ("windows", windows),
        ("curves", list(group_means(windows, ["step", "arm"], list(windows[0])[3:]))),
        ("effects", effects),
        ("means", list(aggregate_effects(effects))),
        ("blocks", blocks),
        ("sensitivity", list(sensitivity(blocks))),
        ("diagnostic_seeds", by_seed),
        ("diagnostics", list(group_means(by_seed, ["arm", "part"], metrics))),
        ("layers", list(group_means(blocks, ["arm", "block", "part"], metrics))),
    ):
        write(dest / (name + ".csv"), data)
    if with_reference:
        view_tail_head_muon.build(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument("--with-reference", action="store_true")
    args = p.parse_args()
    report(args.root, args.with_reference)
