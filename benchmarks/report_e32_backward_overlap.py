"""Check E32 backward replays and compare them to the concurrent forward schedule."""

import argparse
import json
from pathlib import Path

from .compare_masked_updates import paired
from .report_e32_bins import timings
from .report_e32_route_overlap import verify
from .report_e32_traces import write


def results(folder):
    for path in sorted(folder.glob("e*.json")):
        run = json.loads(path.read_bytes())
        board = int(path.stem[-1])
        verify(folder, board, run)
        assert run["sites"] == {
            key: 6
            for key in run["variants"]
            if key.startswith("nv_side_") and key != "nv_side_count"
        }
        for sample in timings(path, ("adamw", "muon")[board]):
            key = sample["key"]
            if not key.startswith("nv_side_"):
                continue
            result = {
                k: sample[k]
                for k in (
                    "source",
                    "opt",
                    "key",
                    "ms_p50",
                    "ms_p95",
                    "ms_p99",
                    "fwd",
                    "bwd",
                    "opt_ms",
                    "peak_mib",
                )
            }
            for base in ("nv_side_count", "mx_side_count"):
                if base in run["variants"] and base != key:
                    p = paired(run["rows"], base, key)
                    assert p == run["pairs"][base + "_to_" + key]
                    result["vs_" + base] = p["speed"]
                    result["wins_" + base] = sum(v > 1 for v in p["groups"])
                else:
                    result["vs_" + base] = result["wins_" + base] = ""
            yield result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    write(folder / "updates.csv", list(results(folder)))
