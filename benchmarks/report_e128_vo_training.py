"""Check matched O/V weight-gradient training and estimate conditional effects."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from . import report_projection_dy as prior
from .report_e32_masked import OPTS, SEEDS, write

ROOT = prior.e128.ROOT / "weight_gradients"
FLAGS = {
    "o_dw": [False, True, False],
    "v_dw": [False, False, True],
    "ov_dw": [False, True, True],
}
KEYS = ("mx", "nv", *FLAGS)
VIEWS = ("native", "common")


def control(opt, seed):
    path, archive = prior.inputs("E128", opt, seed, prior.ROOT)
    record = json.loads(path.read_bytes())
    ref = json.loads(archive.read_bytes())
    prior.verify(record, "E128", opt, seed, ref)
    assert record["archive"] == prior.digest(archive)
    return record, ref, prior.digest(path)


def verify(doc, key, baseline, ref, digest):
    m = doc["meta"]
    assert m["log_sha256"] == baseline["archive"] and doc["control"] == digest
    for k in (
        "init",
        "params",
        "steps",
        "seed",
        "torch",
        "opt",
        "device",
        "recipe",
        "data",
        "validation",
    ):
        assert m[k] == ref[k]
    assert m["native"] == ref["start_scores"]["B"]
    assert m["endpoints"] == [
        [r["step"], r["native"], r.get("common")]
        for r in ref["rows"]
        if r["arm"] == "B"
    ]
    assert doc["extra"] == baseline["extra"] and doc["extra"]["targets"] == 630784
    assert doc["rng"] == baseline["final"]["nv"]["rng"] and doc["repairs"] == []
    assert doc["key"] == key and doc["flags"] == FLAGS[key]
    assert set(doc["source"]) == {
        "trace_masked_e128.py",
        "train_e128_vo.py",
        "train_masked_e128.py",
    }
    prior.verify_source(doc["source"])
    h = np.asarray(doc["history"])
    assert h.shape == (1500, 3) and np.isfinite(h).all()
    assert (
        (h[:, 0] > 0).all()
        and (h[:, 2] > 0).all()
        and ((h[:, 1] >= 0) & (h[:, 1] <= 1)).all()
    )
    init = ref["history"]["B"][0]
    assert doc["history"][0][:2] == init[:2] and h[0, 2] != init[2]
    assert [r["step"] for r in doc["checks"]] == list(prior.STEPS)
    for row in [*doc["checks"], doc["final"]]:
        for view in VIEWS:
            loss, acc = row[view]
            assert isfinite(loss) and 0 < loss < 100 and 0 <= acc <= 1


def observe(src, opt, seed):
    baseline, ref, digest = control(opt, seed)
    checks = {}
    final = {}
    for key, arm in (("mx", "A"), ("nv", "B")):
        final[key] = baseline["final"][key]
        for r in ref["rows"]:
            if r["arm"] == arm and r["step"] in prior.STEPS:
                checks[key, r["step"]] = {
                    "native": r["native"],
                    "common": r["native"] if arm == "A" else r["common"],
                }
        checks[key, 12] = {
            "native": ref["start_scores"][arm],
            "common": ref["start_scores"][arm] if arm == "A" else None,
        }
    histories = set()
    for key in FLAGS:
        doc = json.loads((src / f"{opt}{seed}_{key}.json").read_bytes())
        verify(doc, key, baseline, ref, digest)
        histories.add(tuple(doc["history"][1]))
        final[key] = doc["final"]
        for r in doc["checks"]:
            checks[key, r["step"]] = r
    assert len(histories) == 3
    rows = []
    for step in (*prior.STEPS, "large"):
        for view in VIEWS:
            if view == "common" and step == 12:
                continue

            def read(k, step=step, view=view):
                return (final[k] if step == "large" else checks[k, step])[view]

            for k in KEYS:
                loss, acc = read(k)
                rows.append(
                    {
                        "opt": opt,
                        "seed": seed,
                        "step": step,
                        "view": view,
                        "key": k,
                        "loss": loss,
                        "accuracy": acc,
                        "delta_nv": loss - read("nv")[0],
                        "pp_nv": 100 * (acc - read("nv")[1]),
                        "delta_mx": loss - read("mx")[0],
                    }
                )
    return rows


def effects(losses):
    o = losses["o_dw"] - losses["nv"]
    v = losses["v_dw"] - losses["nv"]
    joint = losses["ov_dw"] - losses["nv"]
    interaction = joint - o - v
    return {
        "o_only": o,
        "v_only": v,
        "both": joint,
        "o_given_v": joint - v,
        "v_given_o": joint - o,
        "interaction": interaction,
        "o_average": o + interaction / 2,
        "v_average": v + interaction / 2,
    }


def summarize(src=ROOT, out=ROOT):
    rows = [r for opt in OPTS for seed in SEEDS for r in observe(src, opt, seed)]
    summary, contrasts = [], []
    for opt in OPTS:
        for view in VIEWS:
            data = [r for r in rows if (r["opt"], r["view"]) == (opt, view)]
            for step in (1500, "large"):
                selected = [r for r in data if r["step"] == step]
                for k in KEYS:
                    items = [r for r in selected if r["key"] == k]
                    assert [r["seed"] for r in items] == list(SEEDS)
                    deltas = [r["delta_nv"] for r in items]
                    summary.append(
                        {
                            "opt": opt,
                            "view": view,
                            "step": step,
                            "key": k,
                            **{
                                name: mean(r[name] for r in items)
                                for name in (
                                    "loss",
                                    "accuracy",
                                    "delta_nv",
                                    "pp_nv",
                                    "delta_mx",
                                )
                            },
                            "paired_sd": stdev(deltas),
                            "wins": sum(x < 0 for x in deltas),
                            **{
                                str(s): delta
                                for s, delta in zip(SEEDS, deltas, strict=True)
                            },
                        }
                    )
                estimates = [
                    effects({r["key"]: r["loss"] for r in selected if r["seed"] == s})
                    for s in SEEDS
                ]
                for name in estimates[0]:
                    deltas = [e[name] for e in estimates]
                    contrasts.append(
                        {
                            "opt": opt,
                            "view": view,
                            "step": step,
                            "term": name,
                            "mean": mean(deltas),
                            "paired_sd": stdev(deltas),
                            "negative": sum(x < 0 for x in deltas),
                            **{
                                str(s): delta
                                for s, delta in zip(SEEDS, deltas, strict=True)
                            },
                        }
                    )
    out.mkdir(exist_ok=True, parents=True)
    template = Path(__file__).with_name("e128_vo_training.html").read_text()
    data = json.dumps(
        [summary, contrasts, rows], allow_nan=False, separators=(",", ":")
    )
    (out / "index.html").write_text(template.replace("__DATA__", data))
    for name, table in (("scores", rows), ("summary", summary), ("effects", contrasts)):
        write(out / f"{name}.csv", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path, nargs="?", default=ROOT)
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    summarize(args.src, args.out)
