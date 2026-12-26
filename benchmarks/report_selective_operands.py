"""Check same-state operand isolation and summarize errors after the local solve."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import report_e32_selective_dy as study

ROOT = study.ROOT
STEPS = (16, 64, 384, 756, 1128, 1500)
KEYS = ("nv", "qko", "dy", "qko_three")
METRICS = ("dy_only", "partner_only", "both", "kernel")


def verify(d, ref):
    assert d["meta"] == ref["meta"] and d["plan"] == ref["plan"]
    assert set(d["source"]) == set(ref["source"]) | {
        "trace_e32_selective_dy.py",
        "masked_e32_spectrum.py",
    }
    assert all(d["source"][p] == h for p, h in ref["source"].items())
    study.audit.verify_source(d["source"])
    indexed = {
        (r["step"], r["block"], r["role"], r["direction"], r["key"]): r
        for r in d["rows"]
    }
    assert len(indexed) == len(d["rows"]) == 6 * len(STEPS) * 14
    for step in STEPS:
        for b in range(1, 7):
            for role in ("qkv", "o"):
                for direction in ("dx", "dw"):
                    sample = (step, b, role, direction)
                    assert (*sample, "nv") in indexed
                    baseline = indexed[*sample, "nv"]
                    names = {"dy", "partner", "accum", *METRICS}
                    if role == "qkv":
                        names.update(("v", "v_change", "qk"))
                    if direction == "dw":
                        for prefix in (
                            ("dw", "ns") if d["meta"]["opt"] == "muon" else ("dw",)
                        ):
                            names.update(
                                f"{prefix}_{r}_{metric}"
                                for metric in METRICS
                                for r in role
                            )
                    for k in KEYS:
                        if role == "o" and k == "dy":
                            continue
                        assert (*sample, k) in indexed
                        item = indexed[*sample, k]
                        assert np.isfinite(item["outer"]) and item["outer"] > 0
                        stats = item["stats"]
                        base = baseline["stats"]
                        assert set(stats) == names
                        for name, (a, c, e) in stats.items():
                            assert (
                                np.isfinite([a, c, e]).all()
                                and min(a, c) > 0
                                and e >= 0
                            )
                            if name != "accum":
                                assert a == base[name][0]
                            assert (np.sqrt(a) - np.sqrt(c)) ** 2 <= e + 1e-6 * a
                            assert e <= (np.sqrt(a) + np.sqrt(c)) ** 2 * 1.00001
                            if name == "partner" or name.endswith("partner_only"):
                                assert stats[name] == base[name]
                        assert stats["accum"][2] < 1e-4 * stats["accum"][0]
                        assert (
                            stats["accum"][0] == stats["both"][1]
                            and stats["accum"][1] == stats["kernel"][1]
                        )
                        if role == "qkv":
                            if k != "dy" and item["outer"] == baseline["outer"]:
                                assert stats["v_change"][2] == 0
                            np.testing.assert_allclose(
                                np.add(stats["v"], stats["qk"]),
                                stats["dy"],
                                rtol=2e-5,
                                atol=1e-18,
                            )
                        if direction == "dw":
                            for metric in METRICS:
                                np.testing.assert_allclose(
                                    np.sum(
                                        [stats[f"dw_{r}_{metric}"] for r in role],
                                        axis=0,
                                    ),
                                    stats[metric],
                                    rtol=2e-5,
                                    atol=1e-18,
                                )
    return indexed


def summarize(opt, source):
    states, windows = [], []
    for role in ("qkv", "o"):
        for direction in ("dx", "dw"):
            for k in KEYS:
                if k == "dy" and role == "o":
                    continue
                for window, steps in (("early", STEPS[:2]), ("late", STEPS[2:])):
                    values = []
                    counts = [0, 0]
                    for seed in study.SEEDS:
                        for step in steps:
                            samples = [
                                source[seed][step, b, role, direction, k]
                                for b in range(1, 7)
                            ]
                            nv = [
                                source[seed][step, b, role, direction, "nv"]
                                for b in range(1, 7)
                            ]
                            paired = list(zip(samples, nv, strict=True))
                            counts[0] += sum(
                                r["outer"] != base["outer"] for r, base in paired
                            )
                            counts[1] += (
                                sum(r["stats"]["v_change"][2] > 0 for r in samples)
                                if role == "qkv"
                                else 0
                            )
                            names = sorted(samples[0]["stats"])
                            a = np.sum(
                                [[r["stats"][name] for name in names] for r in samples],
                                axis=0,
                            )
                            values.append(a)
                            for name, (ref, _, err) in zip(names, a, strict=True):
                                states.append(
                                    {
                                        "opt": opt,
                                        "seed": seed,
                                        "step": step,
                                        "role": role,
                                        "direction": direction,
                                        "key": k,
                                        "field": name,
                                        "relative": np.sqrt(err / ref),
                                    }
                                )
                    z = np.stack(values)
                    for j, name in enumerate(names):
                        ref, actual, err = z[:, j].T
                        rel = np.sqrt(err / ref)
                        windows.append(
                            {
                                "opt": opt,
                                "role": role,
                                "direction": direction,
                                "key": k,
                                "window": window,
                                "field": name,
                                "relative": np.median(rel),
                                "max": rel.max(),
                                "norm": np.median(np.sqrt(actual / ref)),
                                "outer_changed": counts[0],
                                "v_changed": counts[1] if role == "qkv" else None,
                                "layers": 6 * len(rel),
                                "states": len(rel),
                            }
                        )
    return states, windows


def by_block(opt, source):
    """Keep the layer axis to expose changes hidden by the pooled error."""
    for window, steps in (("early", STEPS[:2]), ("late", STEPS[2:])):
        for block in range(1, 7):
            for letter in "qkvo":
                role = "o" if letter == "o" else "qkv"
                stats = [
                    source[s][t, block, role, "dw", "nv"]["stats"]
                    for s in study.SEEDS
                    for t in steps
                ]
                for stage in ("dw", "ns") if opt == "muon" else ("dw",):
                    row = {
                        "opt": opt,
                        "window": window,
                        "block": block,
                        "projection": letter,
                        "stage": stage,
                        "states": len(stats),
                    }
                    errors = {}
                    for metric in METRICS:
                        field = f"{stage}_{letter}_{metric}"
                        a, _, e = np.array([r[field] for r in stats]).T
                        errors[metric] = np.sqrt(e / a)
                        row[metric] = np.median(errors[metric])
                    row["x_larger"] = int(
                        np.sum(errors["partner_only"] > errors["dy_only"])
                    )
                    yield row


def report(root=ROOT):
    records, summary, depth = [], [], []
    for opt in study.OPTS:
        source = {}
        for seed in study.SEEDS:
            path = f"{opt}{seed}.json"
            ref = json.loads((root / path).read_bytes())
            study.verify(ref, opt, seed)
            doc = json.loads((root / ("operands_" + path)).read_bytes())
            source[seed] = verify(doc, ref)
        a, b = summarize(opt, source)
        records.extend(a)
        summary.extend(b)
        depth.extend(by_block(opt, source))
    return {"operands": summary, "operand_states": records, "depth": depth}


def render(training, replay):
    short = {
        "seeds": [
            {
                f: r[f]
                for f in ("opt", "seed", "key", "delta", "common_delta", "late_delta")
            }
            for r in training["seeds"]
        ],
        "summary": training["summary"],
        "depth": replay["depth"],
        "operands": [
            {
                f: r[f]
                for f in (
                    "opt",
                    "window",
                    "role",
                    "direction",
                    "field",
                    "key",
                    "relative",
                    "v_changed",
                    "layers",
                )
            }
            for r in replay["operands"]
        ],
    }
    template = Path(__file__).with_name("plot_e32_selective_dy.html").read_text()
    return template.replace(
        "__SELECTIVE_DATA__", json.dumps(short, allow_nan=False, separators=(",", ":"))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    root = p.parse_args().root
    replay = report(root)
    for name, rows in replay.items():
        study.write(root / f"{name}.csv", rows)
    (root / "index.html").write_text(render(study.report(root), replay))
