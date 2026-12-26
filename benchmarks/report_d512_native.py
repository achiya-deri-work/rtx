"""Audit the native rounding study and the two smaller routed controls."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median

from . import compare_d512_native as bench
from . import compare_situ_one_pass as moe
from .report_nvfp4_tail import write
from .score_nvfp4_goal import quantile

ROOT = bench.study.ROOT / "update" / "native"
digest = bench.study.frozen.digest
perf = bench.perf


def load(path):
    return json.loads(path.read_text())


def archived(size, stripe):
    key = "stripes" if stripe else ("ordered" if size == 8 else "rotary")
    path = ROOT.parent / key / "lt" / (bench.CASES[size] + ".json")
    return load(path), digest(path)


def update(r, audit=False):
    size = r["size"]
    ref, sig = archived(size, size == 32)
    assert r["board"] == ref["board"] and r["reference"] == sig
    assert r["reverse"] == ref["setup"]["reverse"]
    q = "qkv" if size == 8 else "rotary"
    m = size * 1024
    assert r["counts"] == {
        "situ": 16,
        "o": 16,
        q: 16,
        "bytes": 16 * 4 * (384 * m + 256 * m + 512 - 3 * 4),
    }
    for key in ("nv", "mx") if audit else ("prior", "nv", "mx"):
        mode = "mx" if key == "mx" else "nv"
        record = r["models"][key]
        for field in ("init", "plans", "scores", "end", "rng"):
            assert record[field] == ref["models"][mode][field], (key, field)
        assert len(record["scores"]) == 53 and record["compiler"]["same_rng"]
        stats = r[mode]["history"]
        assert len(stats) == 309 and stats[:53] == record["scores"]
        assert all(
            len(row) == 3 and all(map(isfinite, row)) and row[2] > 0 for row in stats
        )
    for control in ("mx",) if audit else ("prior", "mx"):
        pair = r[f"vs_{control}"]
        assert pair["repeats"] == (16 if control == "mx" else 3)
        groups = pair["groups"]
        assert tuple(g["order"] for g in groups) == perf.ORDERS
        assert all(
            len(g[key]) == 4 and min(g[key]) > 0
            for g in groups
            for key in (control, "nv")
        )
        ratios = [median(g[control]) / median(g["nv"]) for g in groups]
        assert ratios == pair["summary"]["ratios"]
        assert median(ratios) == pair["summary"]["speed"]
        row = {
            "tokens": m,
            "control": control,
            "replays": pair["repeats"],
            "speed": median(ratios),
            "minimum": min(ratios),
            "removed_bytes": r["counts"]["bytes"],
        }
        for name, key in (("control", control), ("inline", "nv")):
            samples = [v for g in groups for v in g[key]]
            for p in (50, 95, 99):
                row[f"{name}_p{p}_ms"] = quantile(samples, p / 100)
            assert row[f"{name}_p50_ms"] == pair["summary"][key]["ms"]
            row[f"{name}_peak_mib"] = r["models"][key]["peak_mib"]
            row[f"{name}_setup_s"] = r["models"][key]["setup_s"]
        row["inline_targets_s"] = 1000 * m / row["inline_p50_ms"]
        yield row


def audit_phases(path, main):
    r = load(path)
    assert r["audit"] == digest(main)
    baseline = load(main)
    for key in ("tokens", "reference", "counts", "roles", "mx", "nv"):
        assert r[key] == baseline[key], key
    assert tuple(r["stages"]) == perf.STAGES
    assert len(list(update(r, True))) == 1
    for key in ("mx", "nv"):
        phases = r["phases"][key]
        assert len(phases) == 16 and all(len(p) == 6 and min(p) > 0 for p in phases)
        yield {
            "tokens": r["size"] * 1024,
            "arm": key,
            **{
                f"{stage}_ms": median(p[i] for p in phases)
                for i, stage in enumerate(perf.STAGES[1:])
            },
            "fb_ms": median(p[0] + p[1] for p in phases),
            "after_backward_ms": median(sum(p[2:]) for p in phases),
            "phase_sum_ms": median(sum(p) for p in phases),
        }


def phase_rows(r, role, m, reverse):
    assert r["exact"]
    assert r["checks"]["prior"][1] == r["checks"]["nv"][1]
    for _, metrics in r["checks"].values():
        assert len(metrics) == {"situ": 5, "qkv": 4, "out": 3, "experts": 5}[role]
        assert all(c > 0.85 and 0 <= e < 0.6 for c, e in metrics)
    for base in ("prior", "mx"):
        data = r["results"][base]
        labels = (base, "nv")[:: -1 if reverse else 1]
        assert data["replays_per_sample"] == 24
        for order, group in zip(perf.ORDERS, data["groups"], strict=True):
            assert [t[0] for t in group] == [labels[c == "B"] for c in order]
            assert all(
                len(t) == 4 and all(isfinite(v) and v > 0 for v in t[1:]) for t in group
            )
        ratios, speed = bench.pair.speed(
            [
                [("mx" if k == base else "nv", *t) for k, *t in group]
                for group in data["groups"]
            ]
        )
        assert speed == data["speed"] and ratios == data["ratios"]
        row = {"role": role, "tokens": m, "control": base}
        for i, name in enumerate(("f", "b", "fb")):
            row[name] = speed[i]
            row[f"{name}_min"] = min(v[i] for v in ratios)
            for label, key in (("control", base), ("inline", "nv")):
                times = [
                    1000 * t[i + 1]
                    for group in data["groups"]
                    for t in group
                    if t[0] == key
                ]
                for p in (50, 95, 99):
                    row[f"{name}_{label}_p{p}_us"] = quantile(times, p / 100)
        row["passed"] = (
            row["f_min"] >= 1.35
            and row["b_min"] >= (1.2 if role in ("qkv", "out") else 1.35)
            if base == "mx"
            else ""
        )
        yield row


def report(root):
    layers, models, phases = [], [], []
    for size in (8, 16, 32):
        main = root / f"model{size}.json"
        models.extend(update(load(main)))
        if size in (8, 32):
            phases.extend(audit_phases(root / f"clock{size}.json", main))
        for role in ("situ", "qkv", "out"):
            for stripe in (False, True) if size == 32 and role == "qkv" else (False,):
                name = f"{role}{size}" + ("stripe" if stripe else "")
                r = load(root / (name + ".json"))
                ref, sig = archived(size, stripe)
                assert r["reference"] == sig and r["board"] == ref["board"]
                assert r["tokens"] == size * 1024 and r["role"] == role
                for row in phase_rows(r, role, r["tokens"], ref["setup"]["reverse"]):
                    layers.append({"name": name, **row})
    for idx in (0, 5):
        shape, _, _, base = moe.config(idx)
        for reverse in (False, True):
            name = f"bank{idx}-{int(reverse)}"
            r = load(root / (name + ".json"))
            assert r["board"] == archived(8 if reverse else 32, False)[0]["board"]
            assert r["shape"] == list(shape) and r["reverse"] == reverse
            assert r["mx"] == base["mx"] and all(
                r["nv"][k] == v for k, v in base["nv"].items()
            )
            assert r["counts"]["routed"] == 1
            for row in phase_rows(
                r, "experts", shape[0] * shape[1] // shape[2], reverse
            ):
                layers.append({"name": name, **row})
    write(root / "models.csv", models)
    write(root / "layers.csv", layers)
    write(root / "phases.csv", phases)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", nargs="?", type=Path, default=ROOT)
    report(p.parse_args().root)
