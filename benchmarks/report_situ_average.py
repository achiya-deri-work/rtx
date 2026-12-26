"""Paired late-window effects of weight averaging on E128 training."""

import argparse
import json
from math import inf, sqrt
from pathlib import Path
from statistics import mean, stdev

from . import report_situ_finish as baseline
from . import train_situ_average as trial
from . import transfer_situ_average as transfer
from .report_nvfp4_tail import write

metric = baseline.metric
KEYS = ("mx", "nv")
VIEWS = ("native", "bf16")
MODES = ("original", "average")


def audit(doc, key, ref, digest):
    assert doc["archive"] == digest and doc["key"] == key
    assert doc["protocol"] == baseline.signature(trial.ROOT / "protocol.md")
    assert doc["script"] == baseline.signature(Path(trial.__file__))
    for field in ("opt", "seed", "init", "device", "torch", "data", "validation"):
        assert doc[field] == ref[field], field
    assert doc["history"] == ref["history"][:3000]
    assert 0 < doc["setup_s"] < inf
    assert 0 < 4 * ref["params"] == doc["accumulator_bytes"] < doc["peak_train_bytes"]
    counts = doc["counts"]
    for name in trial.inline.ROLES:
        assert counts.get(name, 0) == (4 if key == "nv" else 0)
    assert counts.get("bytes", 0) == (trial.inline.REMOVED if key == "nv" else 0)
    prev = 0
    for row, step in zip(doc["rows"], metric.LATE, strict=True):
        assert row["step"] == step and row["samples"] == list(
            range(step - 56, step + 1, 8)
        )
        assert len(row["collect_ms"]) == 8 and all(
            0 < t < inf for t in row["collect_ms"]
        )
        assert 0 < row["publish_ms"] < inf and prev < row["train_ms"] < inf
        prev = row["train_ms"]
        for mode in MODES:
            assert row[mode]["step"] == step
            assert all(metric.valid(row[mode][v]) for v in VIEWS)
        anchor = ref["fixed"][step // 100 - 1]
        assert all(row["original"][k] == anchor[k] for k in ("step", *VIEWS))


def transfer_points(pair):
    nv = pair["nv"]
    obs = nv["transfer"]
    path = trial.study.ROOT / nv["opt"] / f"finish{nv['seed']}.json"
    prior = metric.load(path)
    for k, src in (
        ("archive", path),
        ("protocol", trial.ROOT / "transfer.md"),
        ("script", Path(transfer.__file__)),
        ("live", Path(transfer.live.__file__)),
    ):
        assert obs[k] == baseline.signature(src)
    assert prior["inline"] == nv["archive"]
    assert len(obs["scores"]) == 10 and len({x["weights"] for x in obs["scores"]}) == 10
    for i, (n, m) in enumerate(zip(nv["rows"], pair["mx"]["rows"], strict=True)):
        prior_row = prior["rows"][i]
        assert prior_row["basis"] == "data" and prior_row["control"] == n["original"]
        for j, mode in enumerate(MODES):
            cross = obs["scores"][2 * i + j]
            assert cross["step"] == n["step"] == m["step"] and cross["mode"] == mode
            assert metric.valid(cross["mx"])
            if mode == "original":
                assert cross["mx"] == prior_row["readout"]
            for k, name in enumerate(("loss", "accuracy_pp")):
                scale = 100 if k else 1
                a, b, c = [
                    v[k] * scale
                    for v in (n[mode]["native"], cross["mx"], m[mode]["native"])
                ]
                yield {
                    "opt": nv["opt"],
                    "seed": nv["seed"],
                    "step": n["step"],
                    "mode": mode,
                    "metric": name,
                    "nv": a,
                    "nv_scored_mx": b,
                    "mx": c,
                    "native_gap": a - c,
                    "readout_component": a - b,
                    "training_component": b - c,
                }


def costs(doc):
    rows = doc["rows"]
    return {
        "opt": doc["opt"],
        "seed": doc["seed"],
        "precision": doc["key"],
        "setup_s": doc["setup_s"],
        "peak_train_mib": doc["peak_train_bytes"] / 2**20,
        "accumulator_mib": doc["accumulator_bytes"] / 2**20,
        "train_ms_per_step": rows[-1]["train_ms"] / 2900,
        "collect_ms_per_window": mean(sum(r["collect_ms"]) for r in rows),
        "publish_ms_per_window": mean(r["publish_ms"] for r in rows),
    }


def earlier_stop(doc):
    """Earliest sampled average reaching the same arm's unaveraged endpoint."""
    rows = doc["rows"]
    last = rows[-1]
    anchor = last["original"]["native"]
    match = next(
        (
            r
            for r in rows
            if r["average"]["native"][0] <= anchor[0]
            and r["average"]["native"][1] >= anchor[1]
        ),
        None,
    )
    return {
        "opt": doc["opt"],
        "seed": doc["seed"],
        "precision": doc["key"],
        "final_loss": anchor[0],
        "final_accuracy": anchor[1],
        "final_gpu_ms": last["train_ms"],
        "first_step": match["step"] if match else None,
        "first_loss": match["average"]["native"][0] if match else None,
        "first_accuracy": match["average"]["native"][1] if match else None,
        "first_gpu_ms": match["train_ms"]
        + sum(match["collect_ms"])
        + match["publish_ms"]
        if match
        else None,
    }


def points(pair):
    for mx, nv in zip(pair["mx"]["rows"], pair["nv"]["rows"], strict=True):
        assert mx["step"] == nv["step"]
        for view in VIEWS:
            meta = {
                "opt": pair["nv"]["opt"],
                "seed": pair["nv"]["seed"],
                "step": mx["step"],
                "view": view,
            }
            for j, name in enumerate(("loss", "accuracy_pp")):
                scale = 100 if j else 1
                values = {
                    f"{key}_{mode}": r[mode][view][j] * scale
                    for key, r in (("mx", mx), ("nv", nv))
                    for mode in MODES
                }
                for k in KEYS:
                    values[k + "_effect"] = (
                        values[k + "_average"] - values[k + "_original"]
                    )
                for mode in MODES:
                    values["gap_" + mode] = values["nv_" + mode] - values["mx_" + mode]
                yield {
                    **meta,
                    "metric": name,
                    **values,
                    "gap_change": values["gap_average"] - values["gap_original"],
                }


def reduce_rows(rows, meta):
    assert rows
    return {
        **meta,
        **{
            k: mean(r[k] for r in rows)
            for k in rows[0]
            if k.startswith(("nv_", "mx_", "gap_"))
        },
    }


def group(rows, fields):
    blocks = {}
    for row in rows:
        key = tuple(row[k] for k in fields)
        blocks.setdefault(key, []).append(row)
    for key, block in blocks.items():
        yield dict(zip(fields, key, strict=True)), block


def by_seed(rows):
    for meta, block in group(rows, ("opt", "seed", "view", "metric")):
        assert tuple(r["step"] for r in block) == metric.LATE
        for window, selected in (("late", block), ("endpoint", block[-1:])):
            yield reduce_rows(selected, {**meta, "window": window})


def bounds(rows, margins, mode):
    assert tuple(r["seed"] for r in rows) == tuple(metric.SEEDS)
    out = {"mode": mode}
    for i, k in enumerate(("loss", "accuracy_pp")):
        delta = [r[k] for r in rows]
        direction = 1 if i == 0 else -1
        out[k + "_delta"] = mean(delta)
        out[k + "_sd"] = stdev(delta)
        out[k + "_bound"] = mean(delta) + direction * metric.T95 * stdev(delta) / sqrt(
            len(delta)
        )
        out[k + "_limit"] = margins[i] * (1 if i == 0 else -100)
    out["passes"] = (
        out["loss_bound"] < out["loss_limit"]
        and out["accuracy_pp_bound"] > out["accuracy_pp_limit"]
    )
    return out


def endpoints(rows, margins):
    for mode in MODES:
        deltas = []
        for seed in metric.SEEDS:
            data = {
                r["metric"]: r["gap_" + mode]
                for r in rows
                if r["seed"] == seed
                and r["window"] == "endpoint"
                and r["view"] == "native"
            }
            deltas.append({"seed": seed, **data})
        yield bounds(deltas, margins, mode)


def summary(rows):
    for meta, block in group(rows, ("opt", "window", "view", "metric")):
        for cohort, sample in (
            ("pilot", block[:1]),
            ("repeat", block[1:]),
            ("all", block),
        ):
            if not sample or (len(block) == 1 and cohort == "all"):
                continue
            yield reduce_rows(
                sample,
                {
                    **meta,
                    "cohort": cohort,
                    "n": len(sample),
                    "gap_change_sd": stdev(r["gap_change"] for r in sample)
                    if len(sample) > 1
                    else None,
                },
            )


def report(folder, pilot=False):
    tables = {k: [] for k in ("points", "seeds", "costs", "summary", "endpoints")}
    tables["transfer"] = []
    tables["stops"] = []
    for opt in ("muon", "adamw"):
        rows = []
        refs = []
        for seed in metric.SEEDS[:1] if pilot else metric.SEEDS:
            mx, nv, hx, hn = baseline.controls(opt, seed)
            refs.append(mx)
            pair = {}
            for key, ref, digest in (("mx", mx, hx), ("nv", nv, hn)):
                doc = metric.load(folder / opt / f"{key}{seed}.json")
                audit(doc, key, ref, digest)
                pair[key] = doc
                tables["costs"].append(costs(doc))
                tables["stops"].append(earlier_stop(doc))
            rows.extend(points(pair))
            if seed != 711:
                tables["transfer"].extend(transfer_points(pair))
        seeds = list(by_seed(rows))
        tables["points"].extend(rows)
        tables["seeds"].extend(seeds)
        tables["summary"].extend(summary(seeds))
        if not pilot:
            margins = metric.load(trial.control.ROOT / opt / "margins.json")
            assert margins == trial.control.frozen(refs)
            tables["endpoints"].extend(
                {"opt": opt, **r} for r in endpoints(seeds, margins)
            )
    for name, data in tables.items():
        if data:
            write(folder / f"{name}.csv", data)
    if not pilot:
        template = Path(__file__).with_suffix(".html").read_text()
        data = json.dumps(tables["points"], allow_nan=False, separators=(",", ":"))
        (folder / "index.html").write_text(template.replace("__POINTS__", data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=trial.ROOT)
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    report(a.folder, a.pilot)
