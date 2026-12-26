"""Verify per-arm replay and timing evidence for E32 reduction fusions."""

import argparse
import json
from pathlib import Path
from statistics import median

from .compare_masked_updates import order, paired
from .report_e32_route_overlap import verify
from .report_e32_stack import distribution
from .report_e32_traces import write

MX = "mx_side_count"
NV = "nv_side_direct_count"


def check(path, board, run):
    verify(path.parent, board, run)
    labels = list(run["variants"])
    assert labels[:2] == [MX, NV] and len(labels) > 2
    assert run["meta"]["opt"] == ("adamw", "muon")[board]
    assert run["meta"]["seed"] == 741
    assert run["sites"] == {
        k: [0 if k.startswith("mx") else 6, 0 if k == NV else 6] for k in labels[1:]
    }
    assert [r["step"] for r in run["checks"]] == [12, 140, 268, 396, 524]
    for k in labels:
        assert len(run["history"][k]) == 524
        if k.startswith("nv"):
            assert run["plans"][k] == run["plans"][NV]
        assert [r["step"] for r in run["rows"] if r["key"] == k] == list(
            range(44, 525, 32)
        )
    assert [r["key"] for r in run["rows"]] == [
        k for g in range(4) for k in order(labels, g, run["reverse"])
    ]
    for i, a in enumerate(labels):
        for b in labels[i + 1 :]:
            assert paired(run["rows"], a, b) == run["pairs"][a + "_to_" + b]


def results(folder):
    for path in sorted(folder.glob("e*.json")):
        board = int(path.stem[-1])
        data = json.loads(path.read_bytes())
        check(path, board, data)
        times = {}
        for k in data["variants"]:
            samples = [r for r in data["rows"] if r["key"] == k]
            phase = {
                p: median(s["phase_ms"][i] for s in samples)
                for i, p in enumerate(("fwd", "bwd", "opt_ms"))
            }
            times[k] = distribution([s["wall_ms"] for s in samples], "ms") | phase
        for k, v in times.items():
            ref = "mx" + k[2:]
            baseline = MX if k.startswith("mx") else NV
            matched = k.startswith("nv") and ref in times
            if not matched:
                ref = MX
            speed = paired(data["rows"], ref, k)
            gain = paired(data["rows"], baseline, k)
            yield dict(
                source=path.name,
                optimizer=data["meta"]["opt"],
                arm=k,
                **v,
                peak_mib=data["setup"][k]["peak"] / 2**20,
                reference=ref,
                vs_mx=speed["speed"] if baseline == NV else "",
                vs_control=gain["speed"],
                wins=sum(g > 1 for g in gain["groups"]),
                forward_saved_us=(times[baseline]["fwd"] - v["fwd"]) * 1000,
                gap_ms=max(0, v["ms_p50"] - times[ref]["ms_p50"] / 1.25)
                if baseline == NV
                else "",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    folder = p.parse_args().folder
    write(folder / "updates.csv", list(results(folder)))
