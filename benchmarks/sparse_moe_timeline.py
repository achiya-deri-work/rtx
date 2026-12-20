"""Summarize profile_sparse_moe Nsight Systems SQLite exports and Compute CSVs."""

import argparse
import csv
import gzip
import itertools
import json
import sqlite3
from collections import Counter
from pathlib import Path

BACKWARD = (
    "pack_weights_T",
    "pack_dY_X",
    "down_dX",
    "gate_derivative_pack",
    "route_grad",
    "down_dW",
    "gate_dX",
    "gate_dW",
    "reduce_dX",
)
FORWARD = {
    "nvfp4": (
        "x_amax",
        "outer",
        "gu_amax",
        "outer",
        "x_pack",
        "gather",
        "gu_pack",
        "gate_mm",
        "silu_amax",
        "outer",
        "down_amax",
        "outer",
        "down_pack",
        "down_mm",
        "combine",
    ),
    "mxfp8": ("pack", "gather", "gate_glu", "down_mm", "combine"),
}


def kernels(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        for name, start, end in db.execute(
            "SELECT text,start,end FROM NVTX_EVENTS WHERE end IS NOT NULL"
        ):
            if not name or name.partition("_")[0] not in (*FORWARD, "bf16"):
                continue
            rows = list(
                db.execute(
                    """SELECT k.start,k.end,s.value as name,d.value as symbol,
                gridX*gridY*gridZ as blocks, blockX*blockY*blockZ as threads,
                registersPerThread as regs, dynamicSharedMemory as shared
                FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
                JOIN StringIds d ON d.id=k.demangledName
                WHERE k.start>=? AND k.end<=? ORDER BY k.start""",
                    (start, end),
                )
            )
            if not rows or any(
                a["end"] > b["start"] for a, b in itertools.pairwise(rows)
            ):
                raise ValueError(f"Expected serialized CUDA graph replays in {name}")
            yield name, rows


def classify(row, phase):
    s = row["name"]
    sym = row["symbol"]
    if phase == "update":
        if "FusedAdamMath" in sym:
            return "adamw"
        if "BinaryOpScalarTensorFunctor" in sym:
            return "clip"
        if "LpNormFunctor" in sym:
            return "norm"
        if "converting_copy" in sym:
            return "write_parameters"
        return "update_other"
    if "FlatColumns" in s:
        return "router_columns"
    if "QuantileKernel" in s:
        return "router_quantile"
    if "routing_" in s:
        return "router_other_native"
    if "flash_" in s:
        return "flash_attention"
    if s == "Kernel2":
        return "dense_mm"
    if "converting_copy" in sym:
        return "publish_grads"
    if "rms_norm" in s:
        return "rms_fusions"
    return "other"


def full(name, rows):
    phase = name.rsplit("_", 1)[1]
    labels = [classify(r, phase) for r in rows]
    if phase == "model":
        fmt = name.partition("_")[0]
        # The compiled graph folds the input maximum into RMSNorm. The
        # remaining contiguous expert region starts after routing metadata.
        for i, r in enumerate(rows):
            if "PackedInputGather" in r["name"] or "Gathertokens" in r["name"]:
                stages = FORWARD[fmt]
                if fmt == "nvfp4":
                    stages = stages[1:]
                start = i - stages.index("gather")
                end = start + len(stages)
                combine = "TokenReduce" if fmt == "nvfp4" else "RoutedMovement"
                if (
                    "Metadata" not in rows[start - 1]["name"]
                    or combine not in rows[end - 1]["name"]
                    or "PingPong" not in rows[end - 2]["name"]
                ):
                    raise ValueError("Unexpected forward boundary")
                labels[start : start + len(stages)] = ["fwd." + x for x in stages]
            if "Preparetokens" in r["name"]:
                if (
                    "QuantPortfolio" not in rows[i - 1]["name"]
                    or "MetadataBackward" not in rows[i + 8]["name"]
                ):
                    raise ValueError("Unexpected backward boundary")
                labels[i - 1 : i + 8] = ["bwd." + x for x in BACKWARD]
        if labels.count("fwd.combine") != 24 or labels.count("bwd.reduce_dX") != 24:
            raise ValueError("Expected eight layers and three replays")
    us = Counter()
    for label, r in zip(labels, rows, strict=True):
        us[label] += (r["end"] - r["start"]) / 3000
    return {
        "us": dict(us),
        "kernels": len(rows) // 3,
        "columns": sorted(
            {(r["blocks"], r["threads"]) for r in rows if "FlatColumns" in r["name"]}
        ),
    }


def expert(name, rows, path):
    fmt = name.partition("_")[0]
    ops = FORWARD[fmt] + BACKWARD
    with (path / (fmt + "expert.csv")).open() as f:
        counters = [r for r in csv.DictReader(f) if r["ID"]]
    n = len(ops)
    if len(rows) != n * 3:
        raise ValueError("Unexpected kernel count")
    report = []
    for i, (op, c) in enumerate(zip(ops, counters, strict=True)):
        batch = rows[i::n]
        k = batch[0]
        if (
            int(c["ID"]) != i
            or not all(r["name"] == k["name"] for r in batch)
            or k["name"] not in c["Kernel Name"]
        ):
            raise ValueError(
                f"Counter mismatch at {op} {k['name'][:52]} {c['Kernel Name'][:52]}"
            )

        def metric(key, row=c):
            return float(row[key].replace(",", ""))

        report.append(
            {
                "op": op,
                "us": [(r["end"] - r["start"]) / 1000 for r in batch],
                "blocks": k["blocks"],
                "threads": k["threads"],
                "regs": k["regs"],
                "smem": k["shared"],
                "dram_pct": metric(
                    "dram__throughput.avg.pct_of_peak_sustained_elapsed"
                ),
                "tensor_active_pct": metric(
                    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"
                ),
                "occupancy_pct": metric(
                    "sm__warps_active.avg.pct_of_peak_sustained_active"
                ),
                "l2_MB": metric("lts__t_bytes.sum") / 1e6,
                "local_sectors": sum(
                    metric("l1tex__t_sectors_pipe_lsu_mem_local_op_" + op + ".sum")
                    for op in ("ld", "st")
                ),
            }
        )
    return report


def router_counters(path):
    """Match the five ordered forward iterations for each geometry."""
    fields = {
        "xu_elapsed_pct": "sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_elapsed",
        "xu_active_pct": "sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active",
        "fma_pct": "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_elapsed",
        "dram_pct": "dram__throughput.avg.pct_of_peak_sustained_elapsed",
        "occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
        "long_scoreboard_pct": "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
        "math_throttle_pct": "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct",
    }
    with (path / "router.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["ID"]]
    if len(rows) != 30:
        raise ValueError(
            "Expected two forward passes of five row/partial/apply iterations"
        )
    result = []
    for i, row in enumerate(rows):
        stage = ("FlatRows", "partials", "apply")[i % 3]
        if stage not in row["Kernel Name"]:
            raise ValueError("Unexpected Sinkhorn kernel order")
        values = {k: float(row[v].replace(",", "")) for k, v in fields.items()}
        result.append(
            {
                "stage": stage,
                "grid": row["Grid Size"],
                "block": row["Block Size"],
                **values,
            }
        )
    return result


def summarize(path):
    result = {"full": {}, "frozen": {}, "router_counters": router_counters(path)}
    for stem in ["tracefull", "tracewide"]:
        for name, rows in kernels(path / (stem + ".sqlite")):
            result["full"][name] = full(name, rows)
    # The BF16 reference uses native autograd. Only match the shared
    # optimizer and master-gradient copies, without assuming expert boundaries.
    reference = path / "tracebfupdate.sqlite"
    if reference.exists():
        for name, rows in kernels(reference):
            if name == "bf16_update":
                result["full"][name] = full(name, rows)
            elif name == "bf16_model":
                copies = [r for r in rows if classify(r, "model") == "publish_grads"]
                result["bf16_publish_grads_us"] = (
                    sum(r["end"] - r["start"] for r in copies) / 3000
                )
    for name, rows in kernels(path / "traceexp.sqlite"):
        if name.endswith("_train"):
            result["frozen"][name] = expert(name, rows, path)
    for stem in (
        "proffull",
        "profexp",
        "sweepflat",
        "scaleoracle",
        "wideroute",
        "widepair",
        "backroute",
        "checkroute",
        "verifyoracle",
    ):
        result[stem] = json.loads((path / (stem + ".json")).read_text())
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_bytes(
        gzip.compress(
            json.dumps(summarize(args.path), allow_nan=False).encode(), mtime=0
        )
    )
