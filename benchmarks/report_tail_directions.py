"""Audit both directions of D512 projection training, with or without matched random draws."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

from . import report_tail_precision as audit
from . import tail_core_readout as core
from . import tail_directions as directions
from . import tail_precision as study
from .report_nvfp4_tail import write
from .report_tail_split import group_means, local_scores


def decompose(values, sync):
    """Ordered effects, plus marginal effects averaged over the opposite precision."""
    base = values["sync_mx" if sync else "nv_situ"]
    f = values["sync_fwd" if sync else "nv_fwd"]
    b = values["nv_bwd"]
    both = values["pre"]
    return {
        "forward_at_mx_bwd": f - base,
        "forward_at_nv_bwd": both - b,
        "backward_at_mx_fwd": b - base,
        "backward_at_nv_fwd": both - f,
        "combined": both - base,
        "interaction": both - f - b + base,
        "forward_mean": ((f - base) + (both - b)) / 2,
        "backward_mean": ((b - base) + (both - f)) / 2,
    }


def effects(root, dest, sync):
    arms = ["nv_situ", *directions.NATIVE, "pre"]
    if sync:
        arms.extend(directions.SYNC)
    observations = []
    differences = []
    for seed in study.SEEDS:
        trials = {a: study.read(root, a, seed) for a in arms}
        for r in trials.values():
            study.match(r, trials["pre"])
            for row in r["records"][1:]:
                if not (
                    0 < row["grad_norm"] <= row["max_norm"]
                    and 0 <= row["clip_rate"] <= 1
                    and all(
                        isfinite(row[k][m])
                        for k in ("common", "native")
                        for m in ("loss", "accuracy")
                    )
                ):
                    raise ValueError("Invalid training observations")
        if len({t["final"] for t in trials.values()}) != len(trials):
            raise ValueError("Duplicate checkpoints")
        if trials["nv_situ"]["rng"] == trials["pre"]["rng"]:
            raise ValueError("Missing stochastic projection draws")
        for end in range(500, 3001, 100):
            window = {a: audit.window(t, end) for a, t in trials.items()}
            for metric in window["pre"]:
                v = {a: w[metric] for a, w in window.items()}
                common = {"step": end, "seed": seed, "metric": metric}
                observations.append({**common, **v})
                for aligned in range(1 + int(sync)):
                    differences.append(
                        {
                            **common,
                            "stream": "aligned" if aligned else "native",
                            **decompose(v, aligned),
                        }
                    )
    means = []
    fields = list(differences[0])[4:]
    groups = {}
    for r in differences:
        groups.setdefault((r["step"], r["metric"], r["stream"]), []).append(r)
    for (end, metric, stream), rows in groups.items():
        result = {"step": end, "metric": metric, "stream": stream}
        for k in fields:
            delta = [r[k] for r in rows]
            result[k] = mean(delta)
            result[k + "_sd"] = stdev(delta)
            result[k + "_higher"] = sum(d > 0 for d in delta)
        means.append(result)
    write(dest / "effects.csv", differences)
    write(dest / "means.csv", means)
    write(dest / "scores_by_stream.csv", observations)
    if sync:
        rows = []
        for r in observations:
            rows.append(
                {
                    "seed": r["seed"],
                    "step": r["step"],
                    "metric": r["metric"],
                    "mx_fwd": r["sync_mx"] - r["nv_situ"],
                    "nv_fwd": r["sync_fwd"] - r["nv_fwd"],
                }
            )
        write(dest / "random_stream.csv", rows)


def attention_effects(obs):
    return {
        "core_at_mx": obs["mx_mx"] - obs["mx_bf16"],
        "core_at_nv": obs["nv_mx"] - obs["nv_bf16"],
        "projections_at_bf16": obs["nv_bf16"] - obs["mx_bf16"],
        "projections_at_mx": obs["nv_mx"] - obs["mx_mx"],
        "combined": obs["nv_mx"] - obs["mx_bf16"],
        "interaction": (obs["nv_mx"] - obs["nv_bf16"])
        - (obs["mx_mx"] - obs["mx_bf16"]),
    }


def vjp_metrics(rows):
    expect = {(p, s) for s in ("dw", "dw_sum4") for p in ("Q", "K", "V", "O")} | {
        ("QKV", "dx"),
        ("O", "dx"),
    }
    if len(rows) != 320 or {
        (r["layer"], r["part"], r["mode"], r["signal"]) for r in rows
    } != {(i, p, m, s) for i in range(16) for p, s in expect for m in ("mx", "nv")}:
        raise ValueError("Incomplete local gradient data")
    for p, s in sorted(expect):
        ref = None
        for mode in ("mx", "nv"):
            terms = [
                r["sums"]
                for r in rows
                if (r["part"], r["signal"], r["mode"]) == (p, s, mode)
            ]
            values = list(map(sum, zip(*terms, strict=True)))
            if ref is not None and values[0] != ref:
                raise ValueError("Different reference gradients")
            ref = values[0]
            yield {"part": p, "signal": s, "mode": mode, **local_scores(values)}


def aligned_readouts(root, dest):
    masks = []
    gradients = []
    for arm in directions.SYNC:
        for seed in study.SEEDS:
            obs = core.check(root, seed, arm)
            for i, metric in enumerate(("loss", "accuracy")):
                scores = {k: mean(o[k][i] for o in obs.values()) for k in obs["2600"]}
                masks.append(
                    {
                        "arm": arm,
                        "seed": seed,
                        "metric": metric,
                        **scores,
                        **attention_effects(scores),
                    }
                )
            g = json.loads((dest / f"vjp-{arm}-{seed}.json").read_text())
            if (g["source"], g["arm"], g["seed"], g["final"]) != (
                core.source(),
                arm,
                seed,
                study.read(root, arm, seed)["final"],
            ):
                raise ValueError("VJP readout belongs to a different model")
            gradients.extend(
                {"arm": arm, "seed": seed, **r} for r in vjp_metrics(g["rows"])
            )
    write(dest / "attention_seeds.csv", masks)
    write(
        dest / "attention.csv",
        list(group_means(masks, ["arm", "metric"], list(masks[0])[3:])),
    )
    write(dest / "gradient_seeds.csv", gradients)
    write(
        dest / "gradients.csv",
        list(
            group_means(
                gradients,
                ["arm", "part", "signal", "mode"],
                ["relative_rms", "cosine", "gain"],
            )
        ),
    )


def report(root, native=False):
    dest = root / "directions"
    dest.mkdir(exist_ok=True)
    with directions.experiment():
        arms = ["nv_situ", *directions.NATIVE, "pre"]
        if not native:
            arms.extend(directions.SYNC)
            aligned_readouts(root, dest)
        effects(root, dest, not native)
        audit.report(root, arms, True, dest=dest)
        if not native:
            from .view_tail_directions import build

            build(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=study.ROOT)
    parser.add_argument("--native-only", action="store_true")
    a = parser.parse_args()
    report(a.root, a.native_only)
