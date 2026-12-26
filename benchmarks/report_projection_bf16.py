"""Rebuild the D512 projection study and verify paired timings and choices."""

import csv
import json
from hashlib import sha256
from math import isfinite
from statistics import mean, median

from .report_e32_stack import ORDERS, distribution
from .report_projection_compact import summarize_nodes
from .report_projection_registers import audit, write
from .report_projection_slots import ROOT as SLOTS
from .report_projection_slots import name

ROOT = SLOTS.parent / "native"
BASE = "2_2_2_64_64_2_ring_clamp_6"
WIN = "2_2_2_64_64_4_independent_error_12"


def boundary(data, gpu, device):
    assert data.keys() == {"inside", "split", "joint"}
    for mode in ("split", "inside", "joint"):
        entry = data[mode]
        info = entry["metadata"]
        assert info["device"] == device and name(info["config"]) == WIN
        assert info["reverse"] == bool(gpu)
        assert (info["A"], info["B"]) == (("nv", "mx") if gpu else ("mx", "nv"))
        assert tuple(g["order"] for g in entry["groups"]) == ORDERS
        assert entry["gap_s"] == 4 and entry["warmup"] == 4
        if mode == "joint":
            assert entry["repeats"] == 48
            measurements = {
                "joint": {
                    info[label]: [t for g in entry["groups"] for t in g[label]]
                    for label in ("A", "B")
                }
            }
        else:
            assert entry["repeats"] == 12
            measurements = {}
            for j, phase in enumerate(("forward", "backward")):
                samples = {}
                for arm in ("mx", "nv"):
                    rows = entry["phase_ms"][arm]
                    assert len(rows) == 192
                    samples[arm] = [
                        mean(x[j] for x in rows[i : i + 12]) for i in range(0, 192, 12)
                    ]
                measurements[phase] = samples
        for phase, arms in measurements.items():
            row = {"gpu": gpu, "mode": mode, "phase": phase}
            for k in ("mx", "nv"):
                row.update(distribution([v * 1000 for v in arms[k]], k + "_us"))
            ratios = [
                median(arms["mx"][i : i + 4]) / median(arms["nv"][i : i + 4])
                for i in range(0, 16, 4)
            ]
            row.update(
                speed=1 / median(1 / x for x in ratios),
                minimum=min(ratios),
                maximum=max(ratios),
            )
            yield row


def unmarked(data, gpu, device, source):
    assert set(data) == {
        "mx_split_vs_nv_split",
        "mx_joint_vs_nv_joint",
        "nv_split_vs_nv_joint",
        "mx_split_vs_mx_joint",
    }
    for pair, record in sorted(data.items()):
        a, b = pair.split("_vs_")
        info = record["metadata"]
        assert (
            info["device"] == device
            and info["source"] == source
            and name(info["config"]) == WIN
        )
        assert info["reverse"] == bool(gpu)
        assert (info["A"], info["B"]) == ((b, a) if gpu else (a, b))
        assert (
            record["repeats"] == 48 and record["gap_s"] == 4 and record["warmup"] == 4
        )
        groups = record["groups"]
        assert tuple(g["order"] for g in groups) == ORDERS
        first, second = "BA" if gpu else "AB"
        ratio = [median(g[first]) / median(g[second]) for g in groups]
        row = {"gpu": gpu, "control": a, "candidate": b}
        for label, key in (("control", first), ("candidate", second)):
            row.update(
                distribution([1000 * t for g in groups for t in g[key]], label + "_us")
            )
        row.update(
            speed=1 / median(1 / x for x in ratio),
            minimum=min(ratio),
            maximum=max(ratio),
        )
        yield row


def rebuild(root=ROOT, output=ROOT):
    devices = set()
    joints = []
    ranks, pairs, spans, times = [], [], [], []
    for gpu in (0, 1):
        blobs = [
            (root / f"bfpa{s}{gpu}.json").read_bytes()
            for s in ("scr", "comp", "final", "rep")
        ]
        repeated, trial, final, rep = map(json.loads, blobs)
        assert repeated["device"] == trial["device"] == final["uuid"] == rep["device"]
        devices.add(trial["device"])
        assert repeated["torch"] == trial["torch"] == final["torch"] == rep["torch"]
        assert trial["reverse"] == rep["reverse"] == bool(gpu) != final["reverse"]
        assert sha256(blobs[1]).hexdigest() == final["screen"]
        assert name(final["base"]) == name(rep["plans"]["compact"]) == BASE
        assert name(rep["plans"]["chosen"]) == WIN
        assert trial["source"] == final["source"]
        # The live selector records its own source. The fixed check
        # records the replay driver in its place.
        assert {
            k: v
            for k, v in trial["source"].items()
            if k != "probe_projection_live_slots.py"
        } == {
            k: v for k, v in rep["sources"].items() if k != "check_projection_bf16.py"
        }
        assert len(repeated["us"]) == 52 and repeated["copies"] == 8
        for samples in repeated["us"].values():
            assert len(samples) == 24 and all(isfinite(v) and v > 0 for v in samples)
        assert set(trial["us"]) == {"1_0", "1_1", "8_0", "8_1"}
        keys = trial["us"]["1_1"].keys()
        assert len(keys) == 60
        for key, scores in trial["us"].items():
            assert keys == scores.keys()
            for samples in scores.values():
                assert len(samples) == 16 and all(
                    len(x) == int(key[-1]) + 1 and all(isfinite(y) and y > 0 for y in x)
                    for x in samples
                )
        for n in ("1", "8"):
            values = trial["us"][n + "_1"]
            order = sorted(
                values, key=lambda k, values=values: median(x[0] for x in values[k])
            )
            assert order[0] == name(final["choice"][n])
            if n == "8":
                assert order[0] == WIN
            for i, k in enumerate(order):
                ranks.append(
                    {
                        "gpu": gpu,
                        "calls": int(n),
                        "plan": k,
                        "rank": i + 1,
                        "fwd_us": median(x[0] for x in values[k]),
                        "bwd_us": median(x[1] for x in values[k]),
                        "forward_only_us": median(
                            x[0] for x in trial["us"][n + "_0"][k]
                        ),
                    }
                )
            assert set(final["results"][n]) == {"mx", "serial", "mx_control"}
            for base, record in sorted(final["results"][n].items()):
                assert record["replays_per_sample"] == 12
                row = {
                    "gpu": gpu,
                    "study": "selection",
                    "calls": int(n),
                    "base": "compact" if base == "serial" else "mx",
                    "candidate": BASE if base == "mx_control" else order[0],
                }
                pairs.append(audit(row, record, final["reverse"]))
        assert set(rep["pairs"]) == {
            "1_mx",
            "8_mx",
            "8_ring",
            "8_original_fit",
            "8_compact",
        }
        for case, record in sorted(rep["pairs"].items()):
            n, base = case.split("_", 1)
            assert record["replays_per_sample"] == 12
            row = {
                "gpu": gpu,
                "study": "fixed",
                "calls": int(n),
                "base": base,
                "candidate": WIN,
            }
            pairs.append(audit(row, record, rep["reverse"]))
        diag = rep["diagnostic"]
        assert (
            diag["repeats"] == 128 and diag["gap_s"] == 4 and len(diag["groups"]) == 4
        )
        ratios = [median(g["B"]) / median(g["A"]) for g in diag["groups"]]
        assert 1 / median(ratios) == diag["summary"]["speedup_a_over_b"]
        trace = json.loads((root / f"bfpatrace{gpu}.json").read_bytes())
        assert trace["device"] == rep["device"] and trace["plans"] == rep["plans"]
        names = {k: k for k in ("mx", "compact", "original_fit", "chosen")}
        with (root / f"bfpatrace{gpu}.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 512 and {tuple(x) for x in trace["order"]} == {
            (k, n) for k in names for n in (1, 8)
        }
        for j, s in enumerate(summarize_nodes(rows, trace["order"], gpu, names)):
            assert (
                s["pack_threads"]
                == {"mx": 256, "compact": 192, "original_fit": 384, "chosen": 384}[
                    s["arm"]
                ]
            )
            sample = rows[64 * j : 64 * j + 63]
            starts = [int(v["span"]) + int(v["next_gap"]) for v in sample]
            s["launch_period_ns"] = median(starts)
            s["within_128ns"] = sum(abs(t - median(starts)) <= 128 for t in starts)
            spans.append(s)
        times.extend(
            boundary(
                json.loads((root / f"bfpabound{gpu}.json").read_bytes()),
                gpu,
                rep["device"],
            )
        )
        joint = json.loads((root / f"bfpajoint{gpu}.json").read_bytes())
        source = json.loads((root / f"bfpabound{gpu}.json").read_bytes())["joint"][
            "metadata"
        ]["source"]
        joints.extend(unmarked(joint, gpu, rep["device"], source))
    assert len(devices) == 2
    write(output / "joint.csv", joints)
    write(output / "nodes.csv", spans)
    write(output / "boundary.csv", times)
    write(output / "paired.csv", pairs)
    write(output / "screens.csv", ranks)


if __name__ == "__main__":
    rebuild()
