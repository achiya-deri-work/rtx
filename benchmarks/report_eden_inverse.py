"""Check dense two-term reciprocal experiments against the original training runs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .report_dense_packets import timings
from .report_e32_traces import graphs, write

KEYS = ["mx", "guard", "split", "rz", "combined"]


def nodes(sqlite):
    for tag in ("inverse", "directed"):
        for key, _, rows in graphs(sqlite, tag):
            calls = defaultdict(list)
            for _, st, en, kernel, regs, blocks, _, _, _ in rows:
                if "directionpaired" in kernel:
                    family = "gate_up"
                elif "partialsTrue" in kernel:
                    family = (
                        "down"
                        if "rotatedTrue" in kernel
                        else ("qkv" if blocks == 3072 else "out")
                    )
                else:
                    continue
                calls[family, regs].append((en - st) / 1000)
            assert len(calls) == 4
            for (family, regs), durations in calls.items():
                assert len(durations) == 12 * 6
                yield {
                    "arm": key,
                    "family": family,
                    "registers": regs,
                    "updates": 12,
                    "mean_us_per_call": mean(durations),
                    "mean_us_per_update": sum(durations) / 12,
                }


def report(folder, sqlite=None):
    for i in range(2):
        audit = json.loads((folder / f"iaudit{i}.json").read_bytes())
        ref = json.loads((folder / f"iinv{i}.json").read_bytes())
        assert audit["uuid"] == ref["device"] and audit["torch"] == ref["torch"]
        assert (
            audit["checked"] == 3 * 16 * 2**23
            and audit["signed_zeros"]
            and not audit["mismatches"]
        )
    trace = json.loads((folder / "invtrace1.json").read_bytes())
    for key in KEYS[1:]:
        assert trace["history"][key] == ref["history"]["guard"][:24]
        assert trace["scores"][key] == trace["scores"]["guard"]
    write(
        folder / "updates.csv",
        list(timings(folder, ("iinv", "irev"), KEYS, exact=True)),
    )
    if sqlite:
        write(folder / "nodes.csv", list(nodes(sqlite)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--sqlite", type=Path)
    args = parser.parse_args()
    report(args.folder, args.sqlite)
