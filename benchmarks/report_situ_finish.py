"""Verify E128 independent MXFP8 finishes and distinguish training from scoring."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from . import report_situ_h128_learning as metric
from . import report_situ_neighbors as previous
from . import train_situ_finish as job
from .report_nvfp4_tail import write
from .report_situ_h128_pool import CORPUS, stream_hash

signature = job.control.signature
LATE = metric.LATE
MODES = ("nv", "readout", "finish", "mx")


def controls(opt, seed):
    ref = job.control.ROOT / opt
    mx_path = ref / f"mx{seed}.json"
    nv_path = job.inline.ROOT / opt / f"inline{seed}.json"
    mx = previous.checked(mx_path, opt, seed, "mx")
    nv = previous.checked(nv_path, opt, seed, "nv")
    job.inline.verify(nv, metric.load(ref / f"nv{seed}.json"), mx)
    return mx, nv, signature(mx_path), signature(nv_path)


def history(rows):
    assert all(
        metric.valid((loss, acc)) and 0 <= norm < math.inf for loss, acc, norm in rows
    )


def check_branch(row, elapsed, mx, nv, ref, basis):
    assert row["basis"] == basis and row["refstep"] == ref
    assert row["target_ms"] == mx["fixed"][ref // 100 - 1]["ms"]
    start = row["prefix"]
    stop = start + job.LENGTH
    assert elapsed[start] == row["start_ms"]
    assert 0 < row["copy_ms"] < row["tail_ms"] < math.inf
    assert row["ms"] == row["start_ms"] + row["copy_ms"] + row["tail_ms"]
    assert len(row["history"]) == job.LENGTH
    history(row["history"])
    assert row["finish"]["step"] == row["same"]["step"] == stop
    assert elapsed[row["control"]["step"]] == row["control_ms"]
    for key in ("finish", "same", "control"):
        assert all(metric.valid(row[key][view]) for view in ("native", "bf16"))
    assert metric.valid(row["readout"]) and metric.valid(row["same_eval"])
    if basis == "data":
        assert stop == ref
        assert row["same_eval"] == row["readout"] and row["same"] == row["control"]
        old = nv["fixed"][ref // 100 - 1]
        assert all(row["control"][k] == old[k] for k in ("step", "native", "bf16"))
    else:
        assert row["control"]["step"] >= stop > ref
        for clock in ("ms", "control_ms"):
            assert abs(row[clock] / row["target_ms"] - 1) <= 0.002


def audit(d, mx, nv, mx_hash, nv_hash):
    assert d["source"] == signature(Path(job.__file__))
    assert d["study"] == signature(job.ROOT / "protocol.md")
    assert d["mx"] == mx_hash and d["inline"] == nv_hash
    for k in ("seed", "opt", "device", "init", "data", "validation", "torch"):
        assert d[k] == nv[k] == mx[k]
    counts = d["compiled"]
    assert all(counts[k] == 4 for k in job.inline.ROLES)
    assert counts["bytes"] == job.inline.REMOVED
    assert 0 < d["copied_bytes"] < d["peak_bytes"] and d["tensors"] > 0
    assert all(0 < d[k] < math.inf for k in ("setup_s", "mx_setup_s"))
    history(d["history"])
    end = len(d["history"])
    n = min(end, nv["step"])
    assert n >= 3000 and d["history"][:n] == nv["history"][:n]
    assert d["consumed"] == stream_hash(CORPUS, d["seed"], end)
    elapsed = {100: 0.0}
    prev = 100
    for step, ms in d["intervals"]:
        assert prev < step and 0 < ms < math.inf
        elapsed[step] = elapsed[prev] + ms
        prev = step
    assert end == prev == d["rows"][-1]["control"]["step"]
    cases = [(r, b) for b in ("data", "time") for r in LATE]
    for row, (r, b) in zip(d["rows"], cases, strict=True):
        check_branch(row, elapsed, mx, nv, r, b)
        assert row["history"] != d["history"][row["prefix"] : row["finish"]["step"]]


def points(d, mx):
    for row in d["rows"]:
        ref = row["refstep"]
        n = row["control"]
        f = row["finish"]
        same = row["same"]
        base = mx["fixed"][ref // 100 - 1]
        out = {
            "opt": d["opt"],
            "seed": d["seed"],
            "basis": row["basis"],
            "refstep": ref,
            "nv_step": n["step"],
            "finish_step": f["step"],
            "nv_ms": row["control_ms"],
            "finish_ms": row["ms"],
            "mx_ms": row["target_ms"],
            "copy_ms": row["copy_ms"],
            "tail_ms": row["tail_ms"],
        }
        for metric_name, index, scale in (("loss", 0, 1), ("accuracy", 1, 100)):
            for mode, pair in (
                ("nv", n["native"]),
                ("readout", row["readout"]),
                ("finish", f["native"]),
                ("mx", base["native"]),
                ("same", row["same_eval"]),
            ):
                out[f"{mode}_{metric_name}"] = scale * pair[index]
            for mode, val in (("nv", n), ("finish", f), ("mx", base), ("same", same)):
                out[f"{mode}_bf16_{metric_name}"] = scale * val["bf16"][index]
        yield out


def performance(d, mx):
    row = d["rows"][4]
    assert row["refstep"] == 3000 and row["basis"] == "data"
    out = {
        "opt": d["opt"],
        "seed": d["seed"],
        "peak_mib": d["peak_bytes"] / 2**20,
        "setup_s": d["setup_s"],
        "mx_setup_s": d["mx_setup_s"],
        "copy_mib": d["copied_bytes"] / 2**20,
        "copy_ms": row["copy_ms"],
        "matched_history": len(d["history"]),
    }
    for name, t, steps in (
        ("mx", row["target_ms"], mx["history"]),
        ("nv", row["control_ms"], d["history"][:3000]),
        ("finish", row["ms"], d["history"][: row["prefix"]] + row["history"]),
    ):
        assert len(steps) == 3000
        out[name + "_speed"] = row["target_ms"] / t
        out[name + "_targets_s"] = 2900 * mx["tokens"] * 1000 / t
        out[name + "_clipped_pct"] = 100 * mean(h[2] > 1 for h in steps[100:])
        out[name + "_ms"] = t
    return out


def by_seed(rows):
    for basis in ("data", "time"):
        subset = [p for p in rows if p["basis"] == basis]
        assert tuple(p["refstep"] for p in subset) == LATE
        vals = {
            k: mean(r[k] for r in subset)
            for k in subset[0]
            if k.endswith(("_loss", "_accuracy"))
        }
        row = {"opt": rows[0]["opt"], "seed": rows[0]["seed"], "basis": basis, **vals}
        for metric_name in ("loss", "accuracy"):
            for label, left, right in (
                ("readout_effect", "readout", "nv"),
                ("training_effect", "finish", "readout"),
                ("same_steps_training", "finish", "same"),
                ("bf16_training", "finish_bf16", "nv_bf16"),
                ("same_steps_bf16", "finish_bf16", "same_bf16"),
                ("overall", "finish", "nv"),
                ("gap", "finish", "mx"),
            ):
                row[f"{label}_{metric_name}"] = (
                    vals[f"{left}_{metric_name}"] - vals[f"{right}_{metric_name}"]
                )
        yield row


def summarize(rows, margins):
    for basis in ("data", "time"):
        for window in ("end", "late"):
            selected = [
                p
                for p in rows
                if p["basis"] == basis and (window == "late" or p["refstep"] == 3000)
            ]
            for mode in (*MODES, "nv_bf16", "finish_bf16", "mx_bf16"):
                record = {
                    "opt": rows[0]["opt"],
                    "basis": basis,
                    "window": window,
                    "recipe": mode,
                }
                gate = (
                    basis == "data"
                    and window == "end"
                    and mode in ("nv", "readout", "finish")
                )
                for i, metric_name in enumerate(("loss", "accuracy")):

                    def values(key, metric_name=metric_name, selected=selected):
                        return [
                            mean(
                                p[f"{key}_{metric_name}"]
                                for p in selected
                                if p["seed"] == s
                            )
                            for s in metric.SEEDS
                        ]

                    scores = values(mode)
                    refs = values("mx_bf16" if mode.endswith("_bf16") else "mx")
                    deltas = [s - r for s, r in zip(scores, refs, strict=True)]
                    record[metric_name] = mean(scores)
                    record[metric_name + "_delta"] = mean(deltas)
                    record[metric_name + "_sd"] = stdev(deltas)
                    record[metric_name + "_limit"] = (
                        (margins[0] if i == 0 else -100 * margins[1]) if gate else None
                    )
                    record[metric_name + "_bound"] = (
                        mean(deltas)
                        + (1 if i == 0 else -1)
                        * metric.T95
                        * stdev(deltas)
                        / math.sqrt(3)
                        if gate
                        else None
                    )
                record["passes"] = (
                    record["loss_bound"] < record["loss_limit"]
                    and record["accuracy_bound"] > record["accuracy_limit"]
                    if gate
                    else None
                )
                yield record


def report(folder, partial=False):
    tables = defaultdict(list)
    for opt in ("muon", "adamw"):
        group = []
        baselines = []
        for seed in metric.SEEDS:
            path = folder / opt / f"finish{seed}.json"
            if partial and not path.exists():
                continue
            d = metric.load(path)
            refs = controls(opt, seed)
            audit(d, *refs)
            mx, nv = refs[:2]
            baselines.append(mx)
            rows = list(points(d, mx))
            group.extend(rows)
            tables["points"].extend(rows)
            tables["seeds"].extend(by_seed(rows))
            perf = performance(d, mx)
            perf["matched_history"] = min(perf["matched_history"], nv["step"])
            tables["performance"].append(perf)
            print(
                opt,
                seed,
                "speed",
                round(perf["finish_speed"], 4),
                "loss vs readout",
                round(tables["seeds"][-2]["training_effect_loss"], 6),
                flush=True,
            )
        if len(baselines) == 3:
            margins = job.control.frozen(baselines)
            assert margins == metric.load(job.control.ROOT / opt / "margins.json")
            tables["summary"].extend(summarize(group, margins))
    if not partial:
        assert len(tables["points"]) == 60 and len(tables["summary"]) == 56
    for name, rows in tables.items():
        write(folder / f"{name}.csv", rows)
    if not partial:
        page = Path(__file__).with_suffix(".html").read_text()
        data = json.dumps(tables, allow_nan=False, separators=(",", ":"))
        (folder / "index.html").write_text(page.replace("__DATA__", data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=job.ROOT)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    report(args.out, args.partial)
