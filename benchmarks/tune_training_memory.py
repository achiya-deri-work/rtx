"""Select whole training schedules from fresh-process packed_training_memory measurements.

Supply the file paths for one hardware/software setup and only approved modes.
The script does not run GPU candidates or implicitly authorize precision changes.
"""

import argparse
import json
from pathlib import Path

from rtx.autotune import TrainingMeasurement, select_training_plan

GIB = 1 << 30


def measurements(records):
    """Guard against comparing workloads or inputs with different identities."""
    batches = {}
    signature = None
    rows = []
    for r in records:
        model = dict(r["model"])
        n = model.pop("tokens")
        device = r["before"].split(",")[0]
        if device != r["after"].split(",")[0]:
            raise ValueError("GPU changed during measurement")
        key = (r["torch"], device, model, r["init"], r["parameters"])
        if signature is not None and key != signature:
            raise ValueError("mixed device, runtime, model or initialization")
        signature = key
        if batches.setdefault(n, r["batch"]) != r["batch"]:
            raise ValueError("unmatched inputs for a token count")
        if not 0 < r["peak"] <= r["reserved"] or r["external"] < 0:
            raise ValueError("invalid allocator measurement")
        if r.get("retries", 0):
            raise ValueError("allocator retried during timing")
        peak = max(r["reserved"], r.get("warm_reserved", 0)) + r["external"]
        rows.append(TrainingMeasurement(r["mode"], n, peak, r["times"]))
    return rows


def report(records, budgets, *, reserve_bytes=0, tolerance=0.0):
    rows = measurements(records)

    def describe(row):
        return {
            "mode": row.name,
            "tokens": row.units,
            "footprint_bytes": row.peak_bytes,
            "tokens_per_s": row.throughput,
            "samples": len(row.step_ms),
        }

    result = []
    for budget in budgets:

        def select(choices, budget=budget):
            return select_training_plan(
                choices, budget, reserve_bytes=reserve_bytes, throughput_tolerance=tolerance
            )

        winner = select(rows)
        item = {"budget_bytes": budget, "reserve_bytes": reserve_bytes, "selected": None, "largest": None}
        if winner:
            largest = max(r.units for r in rows if r.peak_bytes <= budget - reserve_bytes)
            item.update(
                selected=describe(winner), largest=describe(select(r for r in rows if r.units == largest))
            )
        result.append(item)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path, nargs="+")
    parser.add_argument("--budget-gib", type=float, nargs="+", default=[8, 12, 16, 24, 32])
    parser.add_argument("--reserve-mib", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=0.0)
    args = parser.parse_args()
    result = report(
        (json.loads(p.read_text()) for p in args.measurements),
        [int(n * GIB) for n in args.budget_gib],
        reserve_bytes=args.reserve_mib << 20,
        tolerance=args.tolerance,
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
