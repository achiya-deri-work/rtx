"""Audit the phase timings and identify the same-shape dX and dW launches."""

import argparse
import json
from pathlib import Path
from statistics import median

from .report_nvfp4_tail import write
from .report_situ_adam_pack import pair_rows

ROOT = Path("docs/nvfp4_goal/directional/writeback/order")


def kernels(trace, signature):
    (marker,) = [i for i, t in enumerate(trace) if t["name"] == "Memset (Device)"]
    events = trace[marker + 1 :]
    assert len(events) == 20
    peaks = {
        "down_dw": [768, 128, 256, "pair"],
        "gate_dw": [256, 768, 256, "pair"],
        "dx": [256, 768, 256, "expert_row"],
    }
    assert sorted(signature) == sorted(peaks.values())
    indices = [i for i, t in enumerate(events) if "PingPongGemm" in t["name"]]
    positions = {
        next(k for k, v in peaks.items() if v == s): i
        for s, i in zip(signature, indices, strict=True)
    }
    (positions["reduce"],) = [
        i for i, t in enumerate(events) if "TokenReduce" in t["name"]
    ]
    assert positions["dx"] < positions["reduce"]
    row = {}
    for k, i in positions.items():
        op = events[i]
        assert len(op["samples"]) == 26 and median(op["samples"]) == op["us"]
        row[k + "_index"] = i
        row[k + "_us"] = op["us"]
    return row


def report(folder):
    capture = json.loads((folder / "capture.json").read_text())
    devices = set()
    timings = []
    launches = []
    probes = []
    for i in range(2):
        doc = json.loads((folder / f"orderpair{i}.json").read_text())
        assert doc["reverse"] == bool(i)
        devices.add(doc["uuid"])
        assert set(doc["pairs"]) == {
            "staged-staged_first",
            "dynamic-dynamic_first",
            "dynamic_first-staged_first",
            "dynamic-staged_first",
        }
        for label, groups in doc["pairs"].items():
            rows = list(pair_rows(i, *label.split("-"), groups))
            timings.extend(rows)
            for r in rows:
                if r["phase"] in ("backward", "total"):
                    print(i, label, r["phase"], round(r["paired"], 5), r["passing"])
        assert set(doc["traces"]) == set(capture)
        for k, t in doc["traces"].items():
            assert doc["counts"][k]["routed"] == 1 and doc["counts"][k].get(
                "input_first", 0
            ) == int(k.endswith("_first"))
            launches.append({"device": i, "mode": k, **kernels(t, capture[k])})
        for suffix in ("trace", "ordered"):
            d = json.loads((folder / f"{suffix}{i}.json").read_text())
            assert (d["uuid"], d["torch"], d["reverse"]) == (
                doc["uuid"],
                doc["torch"],
                doc["reverse"],
            )
            assert len(d["samples"]) == 8 and all(
                len(t) == 24 and min(t) > 0 for t in d["samples"].values()
            )
            probes.append(
                {
                    "device": i,
                    "mode": suffix,
                    **{k: median(t) for k, t in d["samples"].items()},
                }
            )
    assert len(devices) == 2
    write(folder / "timing.csv", timings)
    write(folder / "launches.csv", launches)
    write(folder / "residency.csv", probes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=ROOT)
    report(p.parse_args().folder)
