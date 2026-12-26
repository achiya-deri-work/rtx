"""Recheck the D1024 steady-time, equal-token and common-readout comparisons."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

from . import train_tail_thorough as train

ROOT = train.ROOT
DEST = ROOT / "learning"
MILESTONES = train.MILESTONES
LATE = train.LATE
VIEWS = ("native", "bf16", "mx")


def validate(arm, mode, control, batch):
    setup = arm["setup"]
    for key in ("init", "plans", "scores", "end", "rng"):
        if setup[key] != control[key]:
            raise ValueError(("Failed prefix", mode, key))
    if arm["scores"][: train.perf.STEPS] != control["scores"]:
        raise ValueError("Different training prefix")
    stats = np.array(arm["scores"])
    if (
        stats.shape != (arm["step"], 3)
        or not np.isfinite(stats).all()
        or not (
            (stats[:, 0] > 0)
            & (stats[:, 1] >= 0)
            & (stats[:, 1] <= 1)
            & (stats[:, 2] > 0)
        ).all()
    ):
        raise ValueError("Invalid training metrics")
    elapsed = {}
    t = 0.0
    prev = train.perf.WARM
    for step, ms in arm["intervals"]:
        if not 0 < step - prev <= 50 or not 0 < ms < float("inf"):
            raise ValueError("Invalid training interval")
        t += ms
        elapsed[step] = t
        prev = step
    points = arm["records"]
    expected = [("matched", s) for s in MILESTONES] + (
        [("time", s) for s in LATE] if mode == "nv" else []
    )
    if (
        [(r["kind"], r["reference_step"]) for r in points] != expected
        or prev != arm["step"]
        or points[-1]["step"] != prev
    ):
        raise ValueError("Incomplete validation")
    indexed = {}
    last_step = 0
    for r in points:
        if r["step"] <= last_step or r["step"] not in elapsed:
            raise ValueError("Invalid validation order")
        last_step = r["step"]
        if r["ms"] != elapsed[r["step"]] or (
            r["kind"] == "matched" and r["step"] != r["reference_step"]
        ):
            raise ValueError("Unmatched training window")
        if mode == "mx" and r["held"]["native"] != r["held"]["mx"]:
            raise ValueError("MX readout mismatch")
        data = {}
        for kind in VIEWS:
            v = np.asarray(r["held"][kind])
            if (
                v.shape != (train.HELD_SEQUENCES // batch, 2)
                or not np.isfinite(v).all()
                or not ((v[:, 0] > 0) & (v[:, 1] >= 0) & (v[:, 1] <= 1)).all()
            ):
                raise ValueError("Invalid validation")
            data[kind] = v.mean(0)
        indexed[r["kind"], r["reference_step"]] = (r, data)
    return indexed


def results(case, record, control):
    cfg = control["setup"]
    batch = cfg["batch"]
    if (
        record["seed"] != cfg["seed"]
        or record["batch"] != batch
        or record["optimizer"] != cfg["optimizer"]
        or record["board"] != control["board"]
        or record["torch"] != control["torch"]
    ):
        raise ValueError("Different experiment")
    if (
        record["models"]["mx"]["setup"]["init"]
        != record["models"]["nv"]["setup"]["init"]
    ):
        raise ValueError("Different initialization")
    arms = {
        mode: validate(record["models"][mode], mode, control["models"][mode], batch)
        for mode in ("mx", "nv")
    }
    points = []
    for (kind, step), (nv, y) in arms["nv"].items():
        mx, x = arms["mx"]["matched", step]
        if kind == "time" and (
            abs(nv["ms"] / mx["ms"] - 1) > 0.002 or nv["step"] <= step
        ):
            raise ValueError("Not at matched GPU time")
        row = {
            "case": case,
            "seed": cfg["seed"],
            "budget": kind,
            "step": step,
            "nv_step": nv["step"],
            "mx_s": mx["ms"] / 1000,
            "nv_s": nv["ms"] / 1000,
            "mx_targets": step * batch * 512,
            "nv_targets": nv["step"] * batch * 512,
        }
        for view in VIEWS:
            row.update(
                {
                    f"{view}_mx_loss": x[view][0],
                    f"{view}_nv_loss": y[view][0],
                    f"{view}_loss_gap": y[view][0] - x[view][0],
                    f"{view}_mx_acc": 100 * x[view][1],
                    f"{view}_nv_acc": 100 * y[view][1],
                    f"{view}_acc_pp": 100 * (y[view][1] - x[view][1]),
                }
            )
        points.append(row)
    return points


def load(case):
    path = DEST / (case + ".json")
    r = json.loads(path.read_text())
    ref, plans, hashes = train.frozen.load(
        ROOT.parent / path.name, ROOT / "trials" / case
    )
    p = ROOT / ("lt" if ref["setup"]["optimizer"] == "muon" else "model") / path.name
    train.timings(case, p, ref, plans, hashes)
    if r["prefix"] != train.frozen.digest(p) or r["source"] != train.frozen.digest(
        Path(train.__file__)
    ):
        raise ValueError("Changed source or control")
    ctrl = json.loads(p.read_text())
    if [row["shape"] for row in r["solver"]] != [
        row["shape"] for row in ctrl["solver"]
    ] or any(
        v["selected"] and (v["diffs"] != [0] * 10 or v["ms"][1] >= v["ms"][0] * 0.985)
        for v in r["solver"]
    ):
        raise ValueError("Unverified optimizer schedule")
    return r, results(case, r, ctrl)


def audit_corpus(r, corpus):
    h = train.perf.job.digest
    b = r["batch"] * 513

    def digest(part):
        return h([train.torch.from_numpy(part.astype(np.int64))])

    end = r["models"]["nv"]["step"] * b
    held = train.HELD_SEQUENCES * 513
    if end > len(corpus) - held or (r["tokens"], r["extended"], r["held"]) != (
        digest(corpus[: LATE[-1] * b]),
        digest(corpus[:end]),
        digest(corpus[-held:]),
    ):
        raise ValueError("Data mismatch")


def write(path, rows):
    with path.open("w", newline="") as stream:
        w = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run(kinds, verify_data=False):
    points = []
    late = []
    records = []
    corpus = np.load(train.perf.job.TOKENS, mmap_mode="r") if verify_data else None
    for tag in kinds:
        pair = []
        for i in (0, 1):
            case = f"d1024-{tag}-{i}"
            record, series = load(case)
            if verify_data:
                audit_corpus(record, corpus)
            pair.append(record)
            points.extend(series)
            for budget in ("matched", "time"):
                window = [
                    v for v in series if v["step"] in LATE and v["budget"] == budget
                ]
                last = window[-1]
                row = {
                    "case": case,
                    "optimizer": record["optimizer"],
                    "budget": budget,
                    "steps": last["nv_step"],
                    "mx_s": last["mx_s"],
                    "nv_s": last["nv_s"],
                    "throughput_ratio": (last["nv_step"] - train.perf.WARM)
                    / (last["step"] - train.perf.WARM)
                    * last["mx_s"]
                    / last["nv_s"],
                }
                row.update(
                    {
                        k: mean(v[k] for v in window)
                        for k in last
                        if k.startswith(tuple(v + "_" for v in VIEWS))
                        and k not in ("mx_s", "mx_targets")
                    }
                )
                late.append(row)
                print(
                    case,
                    budget,
                    last["nv_step"],
                    round(row["throughput_ratio"], 4),
                    [round(float(row[v + "_loss_gap"]), 6) for v in VIEWS],
                    round(row["native_acc_pp"], 4),
                )
        if (
            pair[0]["tokens"] != pair[1]["tokens"]
            or pair[0]["board"] == pair[1]["board"]
            or pair[0]["seed"] == pair[1]["seed"]
        ):
            raise ValueError("Unpaired seeds or devices")
        if (
            pair[0]["models"]["mx"]["setup"]["init"]
            == pair[1]["models"]["mx"]["setup"]["init"]
        ):
            raise ValueError("Identical initializations across seeds")
        records.extend(pair)
    if len({r["held"] for r in records}) != 1:
        raise ValueError("Different holdouts")
    runtimes = []
    for r in records:
        for mode, v in r["models"].items():
            n = train.perf.WARM
            durations = []
            for step, ms in v["intervals"]:
                if step <= LATE[-1]:
                    durations.append(ms / (step - n))
                n = step
            elapsed = next(rec["ms"] for rec in v["records"] if rec["step"] == LATE[-1])
            q = np.percentile(durations, [50, 95, 99])
            runtimes.append(
                {
                    "optimizer": r["optimizer"],
                    "seed": r["seed"],
                    "format": mode,
                    "steps": v["step"],
                    "matched_ms": elapsed,
                    "setup_s": v["setup"]["setup_s"],
                    "warm_peak_mib": v["setup"]["peak_mib"],
                    "audit_peak_mib": v["setup"]["audit_peak_mib"],
                    "throughput": r["batch"]
                    * 512
                    * (LATE[-1] - train.perf.WARM)
                    * 1000
                    / elapsed,
                    "chunks": len(durations),
                    "p50_ms": q[0],
                    "p95_ms": q[1],
                    "p99_ms": q[2],
                }
            )
    # Partial audits must leave the complete comparison intact.
    if set(kinds) != {"m32", "a16"}:
        return
    write(DEST / "runtime.csv", runtimes)
    write(DEST / "points.csv", points)
    write(DEST / "late.csv", late)
    template = Path(__file__).with_name("tail_learning.html").read_text()
    (DEST / "index.html").write_text(
        template.replace("__POINTS__", json.dumps(points, allow_nan=False))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", choices=("m32", "a16"), nargs="+", default=("m32", "a16"))
    p.add_argument("--verify-data", action="store_true")
    a = p.parse_args()
    with train.perf.batch.mixed.experiment():
        run(tuple(dict.fromkeys(a.cases)), a.verify_data)
