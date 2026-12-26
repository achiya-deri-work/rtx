"""Recheck E32 phase qualifications, kernel traces and tuning screens."""

import argparse
import json
from pathlib import Path
from statistics import median

from benchmarks.archive_sources import same_sources

from . import compare_situ_e32 as task
from .report_nvfp4_tail import write
from .report_situ_adam_pack import pair_rows
from .score_nvfp4_goal import quantile
from .situ_e32_gemm import choices

ROOT = task.ROOT
CASES = task.screen.trace.transfer.CASES
LABELS = {
    "nv": (
        "graph",
        "graph",
        "scatter",
        "rng",
        "rng",
        "transpose",
        "peaks",
        "peaks",
        "partner_z",
        "down_dw",
        "route_scale",
        "hidden",
        "derivative",
        "peaks",
        "peaks",
        "partner_x",
        "dx_scale",
        "dx",
        "combine",
        "gate_dw",
    ),
    "mx": (
        "weights",
        "prepare",
        "hidden",
        "derivative",
        "route_reduce",
        "down_dw",
        "dx",
        "gate_dw",
        "combine",
    ),
}


def load(root, name):
    return json.loads((root / f"{name}.json").read_text())


def check(d, idx, card):
    assert d["shape"] == list(CASES[idx]) and d["case"] == idx
    assert d["reverse"] == bool(card) and d["updates"] == 6 and d["sweep_mib"] == 256
    assert (
        same_sources(
            d["sources"],
            task.sources(idx),
            "1331642aaf90d2201fb0ee22c938cd17dfe75d8823a3ac7d4016cff6ee79ccb7",
            "60ebe293550ef38d8f71fd69f09994d7e78f5d5e6b80692a787e14b0ea8c3d04",
            "bfaa85efb0505379eb8d688e0fd2a23b08171411136e960a0733bda7db30fd23",
            "c637e7659fc2d8ee29ccea6463c4f29028b2e279461aca81bdfa2caef107c58b",
        )
        and d["plan"] == task.PLAN
    )
    assert len(d["groups"]) == 4
    for k in task.ARMS:
        assert d["resident"][k] > 0 and d["setup_s"][k] > 0 and len(d["checks"][k]) == 5
        assert all(0.85 < c <= 1.0001 and 0 <= e < 0.6 for c, e in d["checks"][k])
    for i, group in enumerate(d["groups"]):
        assert [s["key"] for s in group] == list(task.order(i, bool(card)))
    for key in task.ARMS[:2]:
        samples = [
            {k: [r["ms"] for r in g if r["key"] == k] for k in (key, "candidate")}
            for g in d["groups"]
        ]
        for row in pair_rows(card, key, "candidate", samples):
            yield {
                "tokens": CASES[idx][1] * 8,
                **row,
                "pooled": row["base_p50_us"] / row["writer_p50_us"],
                "weakest": min(row[f"group{i}"] for i in range(1, 5)),
            }


def traces(doc, card):
    for key, labels in LABELS.items():
        rows = doc["arms"][key]["trace"]
        (boundary,) = [j for j, x in enumerate(rows) if x["name"].startswith("Memset")]
        for i, (row, label) in enumerate(
            zip(rows[boundary + 1 :], labels, strict=True)
        ):
            assert len(row["samples"]) == 26 and median(row["samples"]) == row["us"]
            if label in ("down_dw", "dx", "gate_dw"):
                assert "PingPongGemm" in row["name"]
            if label in ("partner_z", "partner_x"):
                assert "PartnerTile" in row["name"]
            yield {
                "tokens": doc["shape"][1] * 8,
                "device": card,
                "path": key,
                "launch": i,
                "stage": label,
                "us": row["us"],
                "p95_us": quantile(row["samples"], 0.95),
                "kernel": row["name"][:100],
            }


def screens(root):
    for card, c in enumerate((1024, 512)):
        for role in ("hidden", "down", "gate", "dx"):
            table = load(root, f"gemm{c}_{role}")
            assert set(table) == set(choices(role))
            for name, vals in table.items():
                assert len(vals) == 12 and min(vals) > 0
                yield {
                    "tokens": 8 * c,
                    "device": card,
                    "stage": role,
                    "schedule": name,
                    "us": median(vals),
                    "baseline_us": median(table["base"]),
                }
        for mode in ("warm", "pressure"):
            table = load(root, f"mix{card}")[mode]
            assert len(table) == 20
            for name, vals in table.items():
                assert len(vals) == 24 and min(vals) > 0
                yield {
                    "tokens": 8 * c,
                    "device": card,
                    "stage": "dy_" + mode,
                    "schedule": name,
                    "us": median(vals),
                    "baseline_us": median(table["copys_64_256_0"]),
                }


def window_stats(names, window, candidate):
    assert len(window) == (18 if candidate else 20)
    assert all(0 <= k < len(names) and end > start for k, _, start, end in window)

    def find(fragment):
        return [e for e in window if fragment in names[e[0]]]

    def span(*events):
        return max(e[3] for e in events) - min(e[2] for e in events)

    def overlap(a, b):
        return max(0.0, min(a[3], b[3]) - max(a[2], b[2]))

    (transpose,) = find("TokenTile")
    (scatter,) = find("ScatterRow")
    (hidden,) = find("SmallHidden" if candidate else "adjointHidden")
    (derivative,) = find("CorrectedDerivative")
    (combine,) = find("TokenReduce")
    z, x = find("PartnerTile")
    down, dx, gate = find("PingPongGemm")
    assert "o5121024" in names[down[0]] and "o2561024" in names[gate[0]]
    assert (transpose[1] != scatter[1]) == candidate
    assert (down[1] != hidden[1]) == candidate
    return {
        "span": span(*window),
        "scatter": span(scatter),
        "transpose": span(transpose),
        "dy_overlap": overlap(transpose, scatter),
        "dy_span": span(transpose, scatter),
        "partner_z": span(z),
        "hidden": span(hidden),
        "down_dw": span(down),
        "derivative": span(derivative),
        "down_dw_overlap": overlap(down, hidden) + overlap(down, derivative),
        "adjoint_span": span(down, hidden, derivative),
        "partner_x": span(x),
        "dx": span(dx),
        "combine": span(combine),
        "gate_dw": span(gate),
    }


def overlap_rows(doc, card, device):
    assert (
        same_sources(
            doc["sources"],
            task.sources(0),
            "60ebe293550ef38d8f71fd69f09994d7e78f5d5e6b80692a787e14b0ea8c3d04",
        )
        and doc["device"] == device
    )
    assert set(doc["arms"]) == {"current", task.PLAN}
    for key, arm in doc["arms"].items():
        rows = [window_stats(arm["names"], w, key == task.PLAN) for w in arm["windows"]]
        assert len(rows) == 26
        yield {
            "device": card,
            "path": key,
            **{k + "_us": median(r[k] for r in rows) for k in rows[0]},
        }


def report(root):
    timings = []
    kernels = []
    trials = []
    windows = []
    for i in (5, 0):
        devices = set()
        for card in (0, 1):
            pair = load(root, f"pair{i}gpu{card}")
            timings.extend(check(pair, i, card))
            trace = load(root, f"trace{i}gpu{card}")
            for key in ("shape", "case", "torch", "device", "reverse"):
                assert trace[key] == pair[key]
            assert trace["sources"] == task.screen.trace.task.sources(i)
            devices.add(pair["device"])
            kernels.extend(traces(trace, card))
            if i == 0:
                windows.extend(
                    overlap_rows(load(root, f"window{card}"), card, pair["device"])
                )
            if (card == 0) == (i == 0):
                for family in ("screen", "mtb", "seed", "ztiles"):
                    screen = load(root, f"{family}{card}")
                    assert screen["case"] == i and screen["uuid"] == pair["device"]
                    for k, ms in screen["ms"].items():
                        assert len(ms) == 12
                        trials.append(
                            {
                                "tokens": 8 * CASES[i][1],
                                "device": card,
                                "round": family,
                                "variant": k,
                                **{
                                    ph: 1000 * median(v)
                                    for ph, v in zip(
                                        ("forward", "backward", "adamw", "total"),
                                        zip(*ms, strict=True),
                                        strict=True,
                                    )
                                },
                            }
                        )
        assert len(devices) == 2
    write(root / "timing.csv", timings)
    write(root / "kernels.csv", kernels)
    write(root / "screens.csv", list(screens(root)))
    write(root / "layers.csv", trials)
    write(root / "overlap.csv", windows)
    for r in timings:
        if r["phase"] in ("forward", "backward", "total"):
            print(
                r["tokens"],
                r["device"],
                r["control"],
                r["phase"],
                round(r["paired"], 5),
                r["passing"],
                round(r["weakest"], 5),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", nargs="?", type=Path, default=ROOT)
    report(p.parse_args().root)
