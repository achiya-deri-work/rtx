"""Verify the paired D512 training data, prefixes and measured time windows."""

import json
from pathlib import Path
from statistics import mean

import numpy as np

from . import report_tail_learning as scoring
from . import train_d512_adamw as adam
from . import train_d512_learning as train

ROOT = train.ROOT / "learning"


def read(case, corpus):
    if "-a" in case:
        path, control = train.control(case.replace("-a", "-m"))
        row = json.loads((ROOT / (case + ".json")).read_text())
        muon = json.loads((ROOT / path.name).read_text())
        if (
            row["driver"] != train.audit.source(adam)
            or row["source"] != train.audit.source(train.old)
            or row["schedule"] != train.frozen.digest(path)
            or row["tokens"] != muon["tokens"]
            or row["held"] != muon["held"]
            or any(
                row["prefix"][mode][k] != control["models"][mode][k]
                for mode in ("mx", "nv")
                for k in ("init", "plans")
            )
        ):
            raise ValueError("Mismatched AdamW control")
        scoring.audit_corpus(row, corpus)
        ref = control | {
            "setup": control["setup"] | {"optimizer": "adamw"},
            "models": row["prefix"],
        }
        return row, scoring.results(case, row, ref), "n/a"
    path, control = train.control(case)
    row = json.loads((ROOT / path.name).read_text())
    if (
        row["driver"] != train.audit.source(train)
        or row["source"] != train.audit.source(train.old)
        or row["prefix"] != train.frozen.digest(path)
        or [v["shape"] for v in row["solver"]]
        != [v["shape"] for v in control["solver"]]
        or any(
            v["selected"]
            and (v["diffs"] != [0] * 10 or v["ms"][1] >= v["ms"][0] * 0.985)
            for v in row["solver"]
        )
    ):
        raise ValueError("Mismatched experiment")
    scoring.audit_corpus(row, corpus)
    points = scoring.results(case, row, control)
    return row, points, train.audit.algorithms(row) == train.audit.algorithms(control)


def runtime(case, mode, r, same):
    arm = r["models"][mode]
    end = train.old.LATE[-1]
    prev = train.perf.WARM
    chunks = []
    for step, ms in arm["intervals"]:
        if step > end:
            break
        chunks.append(ms / (step - prev))
        prev = step
    total = next(v["ms"] for v in arm["records"] if v["step"] == end)
    p50, p95, p99 = np.percentile(chunks, [50, 95, 99])
    return {
        "case": case,
        "format": mode,
        "same_solver": same,
        "targets_per_s": (end - train.perf.WARM) * r["batch"] * 512 * 1000 / total,
        "chunks": len(chunks),
        "p50_ms": p50,
        "p95_ms": p95,
        "p99_ms": p99,
        **{k: arm["setup"][k] for k in ("setup_s", "peak_mib", "audit_peak_mib")},
    }


def dashboard(points):
    template = Path(scoring.__file__).with_name("tail_learning.html").read_text()
    replacements = {
        "D1024 × 8": "D512 × 16",
        "D1024": "D512",
        'm32">Muon · 32,768 targets': 'm32">Muon · 32,768 targets · seed 713',
        'a16">AdamW · 16,384 targets': 'm16">Muon · 16,384 targets · seed 714</option><option value="a32">AdamW · 32,768 targets · seed 713</option><option value="a16">AdamW · 16,384 targets · seed 714',
        '<label>Seed<select id="seed"><option value="all">Paired mean</option><option>713</option><option>714</option></select></label>': '<input type="hidden" id="seed" value="all">',
        "These are descriptive comparisons across two initializations.": "Each batch size has one seed. Compare formats within a batch size.",
        "protocol.md": "README.md",
        "__POINTS__": json.dumps(points, allow_nan=False),
    }
    for src, dst in replacements.items():
        if src not in template:
            raise ValueError(("Template drift", src))
        template = template.replace(src, dst)
    return template


def endpoint(series, view):
    """First observed joint match to the MX endpoint that holds thereafter."""
    last = next(
        p
        for p in series
        if p["budget"] == "matched" and p["step"] == train.old.LATE[-1]
    )
    first = None
    for row in sorted(series, key=lambda p: p["nv_step"], reverse=True):
        if (
            row[view + "_nv_loss"] > last[view + "_mx_loss"]
            or row[view + "_nv_acc"] < last[view + "_mx_acc"]
        ):
            break
        first = row
    return {
        "case": last["case"],
        "view": view,
        "target_loss": last[view + "_mx_loss"],
        "target_acc": last[view + "_mx_acc"],
        "mx_s": last["mx_s"],
        "nv_step": first["nv_step"] if first else None,
        "nv_s": first["nv_s"] if first else None,
        "saved_pct": 100 * (1 - first["nv_s"] / last["mx_s"]) if first else None,
    }


def run():
    corpus = np.load(train.perf.job.TOKENS, mmap_mode="r")
    points, late, stats = [], [], []
    holds = set()
    endpoints = []
    for case in (*train.CASES, *(v.replace("-m", "-a") for v in train.CASES)):
        r, series, same = read(case, corpus)
        holds.add(r["held"])
        points.extend(series)
        endpoints.extend(endpoint(series, v) for v in scoring.VIEWS)
        for mode in ("mx", "nv"):
            stats.append(runtime(case, mode, r, same))
        for budget in ("matched", "time"):
            window = [
                p
                for p in series
                if p["budget"] == budget and p["step"] in train.old.LATE
            ]
            last = window[-1]
            result = {
                k: last[k]
                for k in ("case", "seed", "budget", "nv_step", "mx_s", "nv_s")
            }
            result["speed"] = (
                (last["nv_step"] - train.perf.WARM)
                / (last["step"] - train.perf.WARM)
                * last["mx_s"]
                / last["nv_s"]
            )
            for k in last:
                if k.startswith(
                    ("native_", "bf16_", "mx_mx_", "mx_nv_", "mx_loss_gap", "mx_acc_pp")
                ):
                    result[k] = mean(p[k] for p in window)
            result["wins"] = sum(
                int(p["native_loss_gap"] < 0 and p["native_acc_pp"] > 0) for p in window
            )
            late.append(result)
            print(
                case,
                budget,
                *(
                    round(result[k], 6)
                    for k in (
                        "speed",
                        "native_loss_gap",
                        "native_acc_pp",
                        "bf16_loss_gap",
                        "mx_loss_gap",
                        "wins",
                    )
                ),
            )
    if len(holds) != 1:
        raise ValueError("Different holdouts")
    html = dashboard(points)
    scoring.write(ROOT / "endpoints.csv", endpoints)
    for name, data in (("points", points), ("late", late), ("runtime", stats)):
        scoring.write(ROOT / (name + ".csv"), data)
    (ROOT / "index.html").write_text(html)


if __name__ == "__main__":
    with train.perf.batch.mixed.experiment():
        run()
