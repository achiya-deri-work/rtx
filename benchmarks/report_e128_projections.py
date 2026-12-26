"""Audit the trained prefill controls, intervention matrix, and timing pairs."""

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import median

from . import prefill_e128_projections as task
from .report_nvfp4_tail import write
from .snapshot_e128_prefill import STUDY, audit

SHAPES = task.base.SHAPES
TOKENS = [b * t for b, t in SHAPES]


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_origin(record, i, *, runner=task):
    opt = ("adamw", "muon")[i]
    parent = task.DEST / f"timing{i}.json"
    old = load(parent)
    source = STUDY / opt / "fp32_711.json"
    history = audit(source, opt, 711, "fp32")
    assert record["source"] == runner.signature()
    assert record["origin"] == digest(parent)
    for k in ("meta", "router", "observations", "orders", "replays", "policy"):
        assert record[k] == old[k], k
    assert record["gap"] == 4 and record["replays"] == 16
    assert record["orders"] == list(task.base.profile.ORDERS)
    assert record["observations"]
    assert record["policy"] == json.loads(json.dumps(asdict(task.base.POLICY)))
    assert record["meta"]["log"] == digest(source)
    assert all(
        history[k] == v
        for k, v in record["meta"].items()
        if k not in ("log", "weights")
    )
    return old


def check_quality(record, old):
    assert set(record["modes"]) == set(task.CASES)
    for name, mode in record["modes"].items():
        baseline = old["modes"]["mx" if name == "mx" else "nv"]
        assert mode["selected"] == [list(v) for v in task.selection(name)]
        assert mode["plans"] == baseline["plans"]
    return score_rows(record, old, task.CASES, "second_s")


def score_rows(record, old, cases, warm_key):
    assert set(record["captures"]) == set(map(str, TOKENS))
    assert set(record["modes"]) == set(cases)
    opt = record["meta"]["opt"]
    rows = []
    for name, mode in record["modes"].items():
        ref = "mx" if name == "mx" else "nv"
        baseline = old["modes"][ref]
        assert mode["prepare_s"] > 0 and isfinite(mode["prepare_s"])
        if name == ref:
            assert mode["bytes"] == baseline["bytes"]
        else:
            assert (
                old["modes"]["nv"]["bytes"]
                < mode["bytes"]
                < old["modes"]["mx"]["bytes"]
            )
        for i, (shape, call) in enumerate(zip(SHAPES, mode["calls"], strict=True)):
            n = TOKENS[i]
            group = record["captures"][str(n)]
            assert set(group) == set(cases)
            cap = group[name]
            assert (
                call["shape"] == list(shape)
                and len(call["hash"]) == len(cap["hash"]) == 64
            )
            assert all(
                isfinite(t) and t > 0
                for t in (call["first_s"], call[warm_key], cap["compile_s"])
            )
            assert 0 <= cap["eager_relative_l2"] < 0.4
            assert 0 < cap["loss"] < 10 and 0 <= cap["accuracy"] <= 1
            assert cap["targets"] == 1024 * shape[1]
            if name == ref:
                assert call["hash"] == baseline["calls"][i]["hash"]
                prior = old["captures"][str(n)][name]
                for k in ("targets", "accuracy", "loss", "hash"):
                    assert cap[k] == prior[k], (name, n, k)
            nv, mx = group["nv"], group["mx"]
            rows.append(
                {
                    "optimizer": opt,
                    "tokens": n,
                    "mode": name,
                    "bytes": mode["bytes"],
                    "prepare_s": mode["prepare_s"],
                    "first_s": call["first_s"],
                    "warm_s": call[warm_key],
                    **{k: v for k, v in cap.items() if k != "hash"},
                    "delta_loss_nv": cap["loss"] - nv["loss"],
                    "delta_pp_nv": 100 * (cap["accuracy"] - nv["accuracy"]),
                    "delta_loss_mx": cap["loss"] - mx["loss"],
                    "delta_pp_mx": 100 * (cap["accuracy"] - mx["accuracy"]),
                }
            )
    return rows


def compare(record, ref, quality, i, *, runner=task):
    assert record["quality"] == quality and record["reference"] == ref
    names = runner.DIRECT if ref == "mx" else runner.CASES[1:]
    expected = {(n, name) for n in TOKENS for name in names}
    rows = []
    for timing in record["timings"]:
        checked = task.base.paired(timing, bool(i))
        key = (timing["tokens"], timing["other"])
        assert key in expected
        expected.remove(key)
        # The original timing harness labels its first slot "nv" in both tests.
        ratios = [1 / g for g in timing["groups"]]
        speed = median(ratios)
        rows.append(
            {
                "optimizer": ("adamw", "muon")[i],
                "tokens": key[0],
                "reference": ref,
                "mode": key[1],
                **{
                    f"{role}_{p}_us": checked[f"{k}_{p}"]
                    for role, k in (("reference", "nv"), ("mode", "other"))
                    for p in ("p50", "p95", "p99")
                },
                "speed": speed,
                "latency_change_pct": 100 * (median(timing["groups"]) - 1),
                "min": min(ratios),
                "max": max(ratios),
                "direction": "faster"
                if speed >= 1.02 and min(ratios) > 1
                else "slower"
                if speed <= 0.98 and max(ratios) < 1
                else "unclear",
            }
        )
    assert not expected
    return rows


def effects(doc):
    for n in TOKENS:
        group = doc["captures"][str(n)]

        def gain(mode, g=group):
            return g["nv"]["loss"] - g[mode]["loss"]

        gap = gain("mx")
        yield {
            "optimizer": doc["meta"]["opt"],
            "tokens": n,
            "mx_gap": gap,
            "last_gain": gain("last"),
            "last_percent": 100 * gain("last") / gap if gap > 0 else None,
            "qkv_percent_of_last": 100 * gain("qkv") / gain("last")
            if gain("last") > 0
            else None,
            "all_attention_percent": 100 * gain("attention") / gap if gap > 0 else None,
            "first_gain": gain("first"),
            "all_attention_gain": gain("attention"),
            "qkv_gain": gain("qkv"),
            "o_gain": gain("o"),
            "interaction": gain("last") - gain("qkv") - gain("o"),
        }


def report(folder):
    scores, times, attribution = [], [], []
    for i in (0, 1):
        path = folder / f"quality{i}.json"
        doc = load(path)
        old = check_origin(doc, i)
        scores.extend(check_quality(doc, old))
        attribution.extend(effects(doc))
        for base in ("nv", "mx"):
            times.extend(
                compare(load(folder / f"{base}{i}.json"), base, digest(path), i)
            )
    assert len(scores) == 70 and len(times) == 80 and len(attribution) == 10
    publish(folder, scores, times, attribution)


def publish(folder, scores, times, attribution, **options):
    for filename, rows in (
        ("quality", scores),
        ("timing", times),
        ("effects", attribution),
    ):
        write(folder / (filename + ".csv"), rows)
    template = Path(__file__).with_suffix(".html").read_text()
    data = json.dumps(
        {"scores": scores, "times": times, **options},
        allow_nan=False,
        separators=(",", ":"),
    )
    (folder / "index.html").write_text(template.replace("__DATA__", data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=task.ROOT)
    report(p.parse_args().out)
