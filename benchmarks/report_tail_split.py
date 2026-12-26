"""Measure training and readout effects of QKV and O on the matched SiTU model."""

import argparse
import json
from hashlib import sha256
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev

from . import profile_tail_split as profile
from . import report_tail_precision as audit
from . import tail_precision as study
from . import tail_projection_split as split
from . import view_tail_precision
from .report_nvfp4_tail import write

ARMS = ("nv_situ", "nv_qkv", "nv_o", "pre")


def training_effects(values):
    qkv = values["nv_qkv"] - values["nv_situ"]
    out = values["nv_o"] - values["nv_situ"]
    joint = values["pre"] - values["nv_situ"]
    interaction = joint - qkv - out
    return {
        "qkv": qkv,
        "out": out,
        "both": joint,
        "interaction": interaction,
        "qkv_average": qkv + interaction / 2,
        "out_average": out + interaction / 2,
    }


def group_means(rows, keys, values):
    groups = {}
    for r in rows:
        key = tuple(r[k] for k in keys)
        groups.setdefault(key, []).append(r)
    for key, group in groups.items():
        yield {
            **dict(zip(keys, key, strict=True)),
            **{k: mean(r[k] for r in group) for k in values},
        }


def training(root, dest):
    effects = []
    for seed in study.SEEDS:
        trials = {arm: study.read(root, arm, seed) for arm in ARMS}
        if len({r["final"] for r in trials.values()}) != len(trials):
            raise ValueError("Duplicate final weights")
        if trials["nv_qkv"]["rng"] != trials["nv_o"]["rng"]:
            raise ValueError("Split arms used different RNG budgets")
        for r in trials.values():
            study.match(trials["nv_situ"], r)
            if any(
                not (
                    0 < row["grad_norm"] <= row["max_norm"]
                    and 0 <= row["clip_rate"] <= 1
                )
                for row in r["records"][1:]
            ):
                raise ValueError("Invalid gradient or clipping")
        for n in range(500, 3001, 100):
            w = {k: audit.window(v, n) for k, v in trials.items()}
            for metric in w["pre"]:
                effect = training_effects(
                    {arm: scores[metric] for arm, scores in w.items()}
                )
                effects.append({"seed": seed, "step": n, "metric": metric, **effect})
    keys = list(effects[0])[3:]
    means = list(group_means(effects, ["step", "metric"], keys))
    for row in means:
        group = [
            r
            for r in effects
            if r["step"] == row["step"] and r["metric"] == row["metric"]
        ]
        for k in keys:
            row[k + "_sd"] = stdev(r[k] for r in group)
    write(dest / "effects.csv", effects)
    write(dest / "means.csv", means)


def fixed_effects(values):
    if set(values) != set(profile.MASKS) or not all(map(isfinite, values.values())):
        raise ValueError("Incomplete or nonfinite fixed-weight comparison")
    out = {}
    for i, name in enumerate(("qk", "v", "out")):

        def nv(mask, i=i):
            return mask[:i] + "n" + mask[i + 1 :]

        out[name] = values[nv("mmm")] - values["mmm"]
        out[name + "_average"] = mean(
            values[nv(m)] - values[m] for m in profile.MASKS if m[i] == "m"
        )
    out["all"] = values["nnn"] - values["mmm"]
    return out


def read_checkpoint(root, arm, seed):
    data = json.loads((root / "split" / f"readout-{arm}-{seed}.json").read_text())
    ref = study.read(root, arm, seed)
    raw = (root / f"{arm}-{seed}.json").read_bytes()
    pair = arm if arm != "mx" else "nv_qkv"
    state = json.loads((root / f"paired-{pair}-{seed}.json").read_text())[arm][
        "phases"
    ]["state518"]
    if (
        data["name"],
        data["seed"],
        data["source"],
        data["final"],
        data["rng"],
        data["state518"],
        data["reference"],
    ) != (
        arm,
        seed,
        profile.source(),
        ref["final"],
        ref["rng"],
        state,
        sha256(raw).hexdigest(),
    ):
        raise ValueError("Readout does not match the original trajectory")
    if list(map(int, data["results"])) != list(profile.WINDOW):
        raise ValueError("Missing evaluation")
    for step in profile.WINDOW:
        native = ref["records"][step // 100]["native"]
        if data["results"][str(step)][profile.NATIVE[arm]] != [
            native["loss"],
            native["accuracy"],
        ]:
            raise ValueError("Native readout changed")
    return data["results"], data["local"]


def local_scores(sums):
    ref, test, dot, error = sums
    if not all(map(isfinite, sums)) or ref <= 0 or test <= 0 or error < 0:
        raise ValueError("Invalid projection statistics")
    return {
        "relative_rms": sqrt(error / ref),
        "cosine": dot / sqrt(ref * test),
        "gain": dot / ref,
    }


def summarize_local(rows):
    keys = {(r["layer"], r["part"], r["mode"]) for r in rows}
    if len(keys) != len(rows) or keys != {
        (i, name, mode)
        for i in range(16)
        for name in ("Q", "K", "V", "O", "Q_norm", "K_norm")
        for mode in ("m", "n")
    }:
        raise ValueError("Incomplete local measurements")
    for part in ("Q", "K", "Q_norm", "K_norm", "V", "O"):
        for mode in ("m", "n"):
            for start, end in ((0, 16), (0, 4), (4, 12), (12, 16)):
                terms = [
                    r["sums"]
                    for r in rows
                    if r["part"] == part
                    and r["mode"] == mode
                    and start <= r["layer"] < end
                ]
                sums = list(map(sum, zip(*terms, strict=True)))
                yield {
                    "part": part,
                    "mode": mode,
                    "layers": f"{start + 1}-{end}",
                    **local_scores(sums),
                }


def readouts(root, dest):
    masks = []
    effects = []
    local = []
    for arm in profile.NATIVE:
        for seed in study.SEEDS[:2]:
            observations, stats = read_checkpoint(root, arm, seed)
            local.extend(
                {"trained": arm, "seed": seed, **entry}
                for entry in summarize_local(stats)
            )
            for i, metric in enumerate(("loss", "accuracy")):
                means = {
                    m: mean(v[m][i] for v in observations.values())
                    for m in profile.MASKS
                }
                row = {"trained": arm, "seed": seed, "metric": metric}
                masks.append({**row, **means})
                effects.append({**row, **fixed_effects(means)})
    write(dest / "readout_scores.csv", masks)
    write(dest / "local.csv", local)
    write(
        dest / "local_means.csv",
        list(
            group_means(
                local,
                ["trained", "part", "mode", "layers"],
                ["relative_rms", "cosine", "gain"],
            )
        ),
    )
    write(dest / "readout_effects.csv", effects)
    write(
        dest / "readout_means.csv",
        list(group_means(effects, ["trained", "metric"], list(effects[0])[3:])),
    )


def report(root, stage):
    dest = root / "split"
    dest.mkdir(exist_ok=True)
    with split.experiment():
        audit.report(root, ARMS, stage == "quality", dest=dest)
        training(root, dest)
        if stage == "all":
            readouts(root, dest)
        if stage == "all" or (
            stage == "timing" and not (dest / "readout_scores.csv").exists()
        ):
            view_tail_precision.build(dest, fixed=stage == "all")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("quality", "timing", "all"), default="all")
    p.add_argument("--root", type=Path, default=study.ROOT)
    args = p.parse_args()
    report(args.root, args.stage)
