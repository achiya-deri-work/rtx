"""Recover paired pack and GEMM nodes including dependent-launch overlap."""

import argparse
import csv
import json
import sqlite3
import sys
from pathlib import Path


def rows(db, order, *, products=None):
    data = db.execute(
        "SELECT graphId,graphNodeId,start,end,gridX,blockX,registersPerThread,"
        "dynamicSharedMemory,value FROM CUPTI_ACTIVITY_KIND_KERNEL "
        "JOIN StringIds ON shortName=id ORDER BY start"
    ).fetchall()
    if len(data) != 128 * len(order):
        raise ValueError("Expected 64 two-node replays per arm")
    for i, (shape, arm) in enumerate(order):
        nodes = data[128 * i : 128 * (i + 1)]
        if len({r[0] for r in nodes}) != 1 or len({r[1] for r in nodes}) != 2:
            raise ValueError("Expected one pack and one GEMM per graph")
        for j, (pack, gemm) in enumerate(zip(nodes[::2], nodes[1::2], strict=True)):
            pack_name = "MXFP8DualQuant" if arm == "mx" else "Pack"
            product_name = "Gemm" if products is None else products[arm]
            if pack_name not in pack[-1] or product_name not in gemm[-1]:
                raise ValueError("Unexpected node order")
            yield {
                "shape": shape,
                "arm": arm,
                "replay": j,
                "pack_ns": pack[3] - pack[2],
                "gap_ns": gemm[2] - pack[3],
                "gemm_ns": gemm[3] - gemm[2],
                "span_ns": gemm[3] - pack[2],
                "between_ns": nodes[2 * j + 2][2] - gemm[3] if j < 63 else None,
                "pack_ctas": pack[4],
                "gemm_ctas": gemm[4],
                "pack_threads": pack[5],
                "gemm_threads": gemm[5],
                "pack_regs": pack[6],
                "gemm_regs": gemm[6],
                "gemm_dynamic_bytes": gemm[7],
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("meta", type=Path)
    p.add_argument("db", type=Path)
    a = p.parse_args()
    with sqlite3.connect(a.db.resolve().as_uri() + "?mode=ro", uri=True) as db:
        meta = json.loads(a.meta.read_text())
        products = None
        if "cases" in meta and "paired_scale" in meta["cases"]:
            products = {
                "mx": "MXFP8Gemm",
                "fresh": "projection_pipelineCooperative",
                **{k: "WarpProduct" for k in meta["cases"]},
            }
        samples = list(rows(db, meta["order"], products=products))
    writer = csv.DictWriter(
        sys.stdout, fieldnames=list(samples[0]), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(samples)
