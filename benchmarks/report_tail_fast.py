"""Audit interleaved training speed, phase cost and matched learning records."""

import argparse
import csv
import json
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import mean, median

from . import profile_tail_fast as perf
from . import train_tail_fast as train

ROOT = perf.batch.DEST / "speed"


def read(path):
    row = json.loads(path.read_text())
    cfg = row["setup"]
    n = cfg["batch"] * 512
    modes = row["models"]
    if (
        row["source"] != perf.source()
        or row["steps"] != perf.STEPS
        or row["reps"] != perf.REPS
        or cfg["compile"] != "fused"
        or not cfg["tune"]
        or not cfg["profile"]
        or cfg["fast_heads"] != (cfg["optimizer"] == "muon")
        or cfg["reverse"] != (cfg["seed"] == 714)
        or modes["mx"]["init"] != modes["nv"]["init"]
        or modes["mx"]["end"] == modes["nv"]["end"]
        or row["summary"] != perf.summarize(row["groups"], n)
        or row["board"] != perf.batch.read("mx", cfg["seed"])["board"]
        or row["torch"] != perf.batch.read("mx", cfg["seed"])["torch"]
    ):
        raise ValueError(("Recipe mismatch", path))
    for mode, m in modes.items():
        scores = m["scores"]
        c = m["compiler"]
        if (
            len(scores) != perf.STEPS
            or not all(isfinite(v) for r in scores for v in r)
            or not all(l > 0 and 0 <= a <= 1 and g > 0 for l, a, g in scores)
            or not c["same_rng"]
            or c["grad_cosine"] <= 0.995
            or c["grad_relative_l2"] >= 0.10
            or len(m["phases"]["samples"]) != 8
            or not m["phases"]["verified"]
        ):
            raise ValueError(("Invalid update", mode, path))
        for role in ("qkv", "out", "situ"):
            plan = m["plans"][role]
            candidates = perf.layers.plans(mode, role, cfg["shape"][0])
            stats = plan["stats"]
            if (
                json.loads(json.dumps(candidates)) != plan["specs"]
                or len(stats) != len(candidates)
                or not all(
                    max(r["errors"]) <= 0.005 and len(r["samples"]) == 6 for r in stats
                )
                or plan["index"]
                != min(range(len(stats)), key=lambda i: median(stats[i]["samples"]))
            ):
                raise ValueError(("Invalid schedule", mode, path))
    return row


def timings(path):
    raw = read(path)
    cfg = raw["setup"]
    data = raw["summary"]
    info = {
        "file": path.name,
        "gpu": cfg["seed"] - 713,
        "width": cfg["shape"][0],
        "optimizer": cfg["optimizer"],
        "tokens": 512 * cfg["batch"],
    }
    result = {
        **info,
        "speed": data["speed"],
        "min_group": min(data["ratios"]),
        "max_group": max(data["ratios"]),
        "all_pass": data["all_pass"],
    }
    phases = []
    for mode in ("mx", "nv"):
        m = raw["models"][mode]
        t = data[mode]
        for label in ["n", "tps", "ms", "p95", "p99"]:
            result[mode + "_" + label] = t[label]
        for label in ["peak_mib", "audit_peak_mib", "prepare_s", "setup_s"]:
            result[mode + "_" + label] = m[label]
        phases.append(
            {
                **info,
                "mode": mode,
                **{key + "_ms": value for key, value in m["phases"]["median"].items()},
                **m["compiler"],
            }
        )
    mx, nv = [r["forward_ms"] + r["backward_ms"] for r in phases]
    result["fb"] = mx / nv
    result["ms_to_target"] = max(0, data["nv"]["ms"] - data["mx"]["ms"] / 1.3)
    return result, phases


def learning(path):
    run = json.loads(path.read_text())
    s = run["seed"]
    mode = run["mode"]
    ref = perf.batch.read("mx" if mode == "mx" else "pre", s)
    if (
        run["implementation"] != perf.source()
        or run["harness"] != sha256(Path(train.__file__).read_bytes()).hexdigest()
        or run["records"][0] != ref["records"][0]
        or any(
            run[k] != ref[k]
            for k in (
                "tokens",
                "init",
                "heldout",
                "steps",
                "warm",
                "rng",
                "lr",
                "board",
                "policy",
                "torch",
            )
        )
    ):
        raise ValueError("Unmatched training")
    rows = []
    for variant, r in [("previous", ref), ("fast", run)]:
        steady = [a for a in r["records"] if a["step"] > 200]
        if len(steady) != 26 or r["records"][-1]["step"] != 1500:
            raise ValueError("Incomplete training")
        rows.append(
            dict(
                seed=s,
                mode=mode,
                variant=variant,
                tps=8192 * 50 * len(steady) / sum(a["seconds"] for a in steady),
                peak_mib=r["peak"] / 2**20,
                **{
                    label + "_" + metric: mean(a[label][metric] for a in steady[-5:])
                    for label in ("common", "native")
                    for metric in ("loss", "accuracy")
                },
            )
        )
    return rows


def followup(path):
    ref_path = path.parent.parent / path.name
    ref = read(ref_path)
    r = json.loads(path.read_text())
    sustained = path.parent.name == "sustained"
    compiled = path.parent.name in ("compiled", "compiled_lt")
    cfg = r["setup"]
    n = cfg["batch"] * 512
    if (
        sha256(ref_path.read_bytes()).hexdigest() != r["control"]
        or any(r[k] != ref[k] for k in ("torch", "source", "board"))
        or any(
            cfg[k] != ref["setup"][k]
            for k in (
                "batch",
                "shape",
                "seed",
                "reverse",
                "optimizer",
                "fast_heads",
            )
        )
        or cfg["compile"]
        != ("decoder_and_loss" if compiled else ref["setup"]["compile"])
        or r["steps"] != perf.WARM + 16 * r["reps"]
        or r["reps"] != (32 if sustained else perf.REPS)
        or perf.summarize(r["groups"], n) != r["summary"]
    ):
        raise ValueError(("Invalid follow-up", path))
    if compiled:
        # The first pair predates the diagnostic set-comprehension cleanup.
        # See screens/history_fullgraph.diff.
        drivers = {
            sha256(
                Path(__file__).with_name("profile_tail_fullgraph.py").read_bytes()
            ).hexdigest(),
            "3a2f802b989ecb1d441a1ad87db15862d7477c6cee2c8573128606390e515bee",
        }
        if (
            r["tokens"] != ref["tokens"]
            or r["driver"] not in drivers
            or cfg["compile"] != "decoder_and_loss"
        ):
            raise ValueError("Changed fullgraph driver or inputs")
        if path.parent.name == "compiled_lt":
            parent = ref_path.parent / "compiled" / path.name
            prev = json.loads(parent.read_text())
            files = (
                "profile_tail_compiled_lt.py",
                "tail_fast_lt.py",
                "sparse_muon_lt.py",
            )
            if (
                sha256(parent.read_bytes()).hexdigest() != r["compiled_control"]
                or r["solver_source"]
                != sha256(
                    b"".join(Path(__file__).with_name(f).read_bytes() for f in files)
                ).hexdigest()
                or any(
                    r["models"][mode][key] != prev["models"][mode][key]
                    for mode in ("mx", "nv")
                    for key in ("scores", "rng", "end")
                )
            ):
                raise ValueError("Changed compiled optimizer trajectory")
    elif sustained:
        if (
            not r["heldout"]
            or r["driver"]
            != sha256(
                Path(__file__).with_name("sustain_tail_fast.py").read_bytes()
            ).hexdigest()
        ):
            raise ValueError("Missing holdout or changed driver")
    else:
        files = ("profile_tail_lt.py", "tail_fast_lt.py", "sparse_muon_lt.py")
        if (
            r["tokens"] != ref["tokens"]
            or r["solver_source"]
            != sha256(
                b"".join(Path(__file__).with_name(f).read_bytes() for f in files)
            ).hexdigest()
            or not any(x["selected"] for x in r["solver"])
            or any(any(x["diffs"]) for x in r["solver"] if x["selected"])
        ):
            raise ValueError("Invalid solver screen")
    data = r["summary"]
    result = {
        "case": path.name,
        "updates": 16 * r["reps"],
        "speed": data["speed"],
        "min_group": min(data["ratios"]),
        "all_pass": data["all_pass"],
    }
    for mode in ("mx", "nv"):
        m, control = r["models"][mode], ref["models"][mode]
        if (
            m["init"] != control["init"]
            or len(m["scores"]) != r["steps"]
            or not all(isfinite(v) for triple in m["scores"] for v in triple)
        ):
            raise ValueError("Invalid state")
        for label in ("ms", "p95", "p99", "tps"):
            result[mode + "_" + label] = data[mode][label]
        if compiled:
            c = m["compiler"]
            if (
                m["rng"] != control["rng"]
                or not c["same_rng"]
                or c["grad_cosine"] <= 0.995
                or c["grad_relative_l2"] >= 0.1
            ):
                raise ValueError("Changed rounding stream or invalid gradient")
            result[mode + "_cosine"] = c["grad_cosine"]
            result[mode + "_full_vs_partial"] = (
                ref["summary"][mode]["ms"] / data[mode]["ms"]
            )
        elif sustained:
            result[mode + "_loss"], result[mode + "_accuracy"] = m["validation"]
        else:
            if (
                any(m[k] != control[k] for k in ("end", "scores", "rng"))
                or m["phases"]["verified"] != control["phases"]["verified"]
            ):
                raise ValueError("Changed state after solver substitution")
            result[mode + "_optimizer_ms"] = m["phases"]["median"]["optimizer"]
    return result


def report(root):
    pairs = []
    phases = []
    training = []
    for path in sorted(root.glob("d*-*.json")):
        t, p = timings(path)
        pairs.append(t)
        phases.extend(p)
    for path in sorted((root / "training").glob("*.json")):
        training.extend(learning(path))
    for path in sorted((root / "lt_training").glob("*.json")):
        original = root / "training" / path.name
        a = json.loads(original.read_text())
        b = json.loads(path.read_text())
        files = ("train_tail_lt.py", "tail_fast_lt.py", "sparse_muon_lt.py")
        if (
            sha256(original.read_bytes()).hexdigest() != b["control"]
            or b["solver_source"]
            != sha256(
                b"".join(Path(__file__).with_name(f).read_bytes() for f in files)
            ).hexdigest()
            or a["final"] != b["final"]
            or any(
                x[k] != y[k]
                for x, y in zip(a["records"], b["records"], strict=True)
                for k in x.keys() | y.keys()
                if k != "seconds"
            )
        ):
            raise ValueError("Changed long trajectory")
        training.append({**learning(path)[-1], "variant": "lt"})
    extra = [
        (name, [followup(p) for p in sorted((root / name).glob("*.json"))])
        for name in ("lt", "sustained", "compiled", "compiled_lt")
    ]
    for name, rows in [
        ("timings", pairs),
        ("phases", phases),
        ("training", training),
        *extra,
    ]:
        if rows:
            with (root / (name + ".csv")).open("w") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
    for r in pairs:
        print(
            r["file"],
            *(
                round(r[k], 4)
                for k in ("mx_ms", "nv_ms", "speed", "min_group", "fb", "ms_to_target")
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=ROOT)
    with perf.batch.mixed.experiment():
        report(p.parse_args().root)
