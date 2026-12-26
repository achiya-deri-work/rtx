"""Extract pack, GEMM and graph spacing for the one-copy Nsight screen."""

import argparse
import csv
import sqlite3
import sys
from pathlib import Path


def timeline(db):
    kernels = db.execute(
        "SELECT start,end,gridX,blockX,registersPerThread,dynamicSharedMemory,graphNodeId "
        "FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"
    ).fetchall()
    if len(kernels) != 192:
        raise ValueError("Expected three arms with 32 two-node graph replays each")
    for i, name in enumerate(("base", "early_4", "late_4")):
        batch = kernels[64 * i : 64 * (i + 1)]
        if len({r[-1] for r in batch}) != 2:
            raise ValueError("Unexpected CUDA graph nodes")
        for j, (pack, gemm) in enumerate(zip(batch[::2], batch[1::2], strict=True)):
            if pack[2:4] != (2304, 128) or gemm[2:4] != (128, 384):
                raise ValueError("Unexpected kernel launch geometry")
            yield (
                name,
                j,
                pack[1] - pack[0],
                gemm[0] - pack[1],
                gemm[1] - gemm[0],
                batch[2 * j + 2][0] - gemm[1] if j < 31 else None,
                pack[4],
                gemm[4],
                gemm[5],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "arm",
            "sample",
            "pack_ns",
            "gap_ns",
            "gemm_ns",
            "between_graphs_ns",
            "pack_regs",
            "gemm_regs",
            "gemm_smem_bytes",
        ]
    )
    with sqlite3.connect(
        args.database.resolve().as_uri() + "?mode=ro", uri=True
    ) as conn:
        writer.writerows(timeline(conn))
