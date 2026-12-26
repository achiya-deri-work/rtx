"""Extract traffic for two E128 forward graphs from Nsight Compute raw CSV."""

import argparse
import csv
from pathlib import Path

METRICS = {
    "read_bytes": "dram__bytes_op_read.sum",
    "write_bytes": "dram__bytes_op_write.sum",
    "l2_bytes": "lts__t_bytes.sum",
    "registers": "launch__registers_per_thread",
    "occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
}
STAGES = (
    "scan_BlockMaxOverlap",
    "finish_BlockMaxOverlap",
    "overlap_BlockMaxOverlap",
    "SquareWeightsrows256_width768",
    "WarpScatter",
    "situ_edenFused",
    "PingPongGemm",
    "TokenReduce",
    "PingPongGemm",
    "TokenReduce",
)


def report(path):
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        units = next(reader)
        if any(units.get(col) != "byte" for col in list(METRICS.values())[:3]):
            raise ValueError("Export all three traffic metrics with --print-units base")
        rows = list(reader)
    if len(rows) != 2 * len(STAGES):
        raise ValueError("Expected exactly two ten-kernel E128 forwards")
    seen = set()
    for start in (0, len(STAGES)):
        arm = (
            "stream"
            if "StreamingSquareWeights" in rows[start]["Kernel Name"]
            else "cta"
        )
        if arm in seen:
            raise ValueError("Expected one graph per policy")
        seen.add(arm)
        for i, stage in enumerate(STAGES):
            row = rows[start + i]
            name = row["Kernel Name"]
            if stage not in name or (
                i < 4 and (("StreamingSquareWeights" in name) != (arm == "stream"))
            ):
                raise ValueError(f"Unexpected kernel at {start + i}")
            fields = {"arm": arm, "index": i, "stage": stage}
            for k, col in METRICS.items():
                value = row[col].replace(",", "")
                fields[k] = float(value) if k == "occupancy_pct" else int(value)
            yield fields


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    rows = list(report(args.raw))
    with args.out.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
