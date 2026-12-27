"""Decode the compiled 303M encoder trace. Reject unknown graph layouts."""

import argparse
import csv
import gzip
import itertools
import json
import sqlite3
import statistics
from collections import defaultdict
from pathlib import Path


def backend(name):
    if name.startswith("kernel_cutlass_"):
        return "RTX CuTe"
    if name.startswith("triton_"):
        return "Inductor Triton"
    if name in {
        "_project",
        "_native_projection",
        "_projection_dgrad",
        "pack_value_gradient_operand",
    }:
        return "RTX Triton"
    if name in {"Kernel2", "splitKreduce_kernel"}:
        return "vendor GEMM"
    return "ATen CUDA"


def label(rows, *, model_only=False):
    names = [r["name"] for r in rows]

    def find(key):
        return [i for i, s in enumerate(names) if key in s]

    def check(i, token):
        if token not in names[i]:
            raise ValueError(f"Expected {token} at {i}, found {names[i]}")

    def set_range(start, end, phase, component, op, layer=None):
        for i in range(start, end):
            if "phase" in rows[i]:
                raise ValueError(f"overlapping assignment at {i}")
            rows[i].update(phase=phase, component=component, op=op, layer=layer)

    def sequence(start, phase, component, ops, layer=None):
        for j, op in enumerate(ops):
            set_range(start + j, start + j + 1, phase, component, op, layer)

    f, b, u = "forward", "backward", "update"
    att, route, exp, norm = (
        "Attention",
        "Routing",
        "Routed experts",
        "RMSNorm and residual",
    )
    vector = bool(find("VectorQuad"))
    starts = find("mxfp8_quantMXFP8DualQuantKernel" if vector else "cat_split_")
    gathers = find("Gathertokens")
    prep = find("Preparetokens")
    if len(starts) != 8 or len(gathers) != 8 or len(prep) != 8:
        raise ValueError("Expected eight encoder blocks")
    set_range(0, 1, f, norm, "Embedding and pre-attention norm", 1)
    set_range(1, 2, f, att, "RoPE table lookup")
    for l, (a, g) in enumerate(zip(starts, gathers, strict=True), 1):
        check(a + 1, "PingPong" if vector else "Kernel2")
        check(a + 5, "Forwardhk")
        check(a + 7, "_native_projection")
        check(a + 8, "rms_norm")
        sequence(
            a,
            f,
            att,
            [
                "QKV MXFP8 pack" if vector else "QKV weight assembly",
                "QKV MXFP8 GEMM" if vector else "QKV BF16 GEMM",
                "Q norm, RoPE and pack",
                "K norm, RoPE and pack",
                "V pack",
                "MXFP8 attention core",
                "Output weight pack",
                "Output MXFP8 projection and residual",
            ],
            l,
        )
        set_range(a + 8, a + 9, f, norm, "Pre-router norm", l)
        sequence(
            a + 9,
            f,
            route,
            [
                "Token projection",
                "Token normalization",
                "Expert normalization",
                "Affinity GEMM",
                "Affinity nonlinearity",
            ],
            l,
        )
        check(a + 14, "Sinkhorn")
        check(a + 30, "Sinkhorn")
        for i in range(a + 14, a + 31):
            op = (
                "Sinkhorn rows"
                if "FlatRows" in names[i]
                else "Sinkhorn columns"
                if "FlatColumns" in names[i]
                else "Sinkhorn setup and finish"
            )
            set_range(i, i + 1, f, route, op, l)
        set_range(a + 31, a + 34, f, route, "Checks and score conversion", l)
        check(a + 55, "SelectRows")
        check(a + 59, "ConditionKernel")
        for i in range(a + 34, a + 59):
            op = (
                "Row quantiles"
                if "WarpQuantile" in names[i]
                else "Column quantiles"
                if "QuantileKernel" in names[i]
                else "Initial selection"
                if i >= a + 55
                else "Dual price arithmetic"
            )
            set_range(i, i + 1, f, route, op, l)
        check_start = g - 7 - int(l == 1)
        for i in range(a + 59, check_start):
            s = names[i]
            op = (
                "Repair condition"
                if "ConditionKernel" in s
                else "Repair quota"
                if "Quota" in s
                else "Repair top-k"
                if "SelectRows" in s
                else "Repair proposals"
            )
            set_range(i, i + 1, f, route, op, l)
        check(check_start, "ones_like")
        check(g - 4, "StableMetadata")
        set_range(check_start, g - 4, f, route, "Capacity check", l)
        set_range(g - 4, g - 1, f, route, "Routing metadata", l)
        for j, s in enumerate(
            [
                "QuantKernel",
                "Gathertokens",
                "QuantKernel",
                "PingPong",
                "silu",
                "amax",
                "ceil",
                "DualQuant",
                "PingPong",
                "TokenReduce",
                "rms_norm",
            ]
        ):
            check(g - 1 + j, s)
        sequence(
            g - 1,
            f,
            exp,
            [
                "Pack X",
                "Gather",
                "Pack gate/up weights",
                "Gate/up GEMM",
                "SwiGLU and AMAX",
                "Product scale",
                "Product scale",
                "Pack product and down weights",
                "Down GEMM",
                "Combine",
            ],
            l,
        )
        set_range(g + 9, g + 10, f, norm, "MoE residual and next norm", l)
    end = gathers[-1] + 10
    check(end + 3, "silu_split")
    check(end + 4, "softmax_warp_forward")
    check(end + 6, "vectorized")
    head = "LM head and loss"
    set_range(end, end + 3, f, head, "Tied output projection")
    set_range(end + 3, end + 4, f, exp, "Extra saved SwiGLU materialization", 1)
    set_range(end + 4, end + 6, f, head, "Cross entropy")
    set_range(end + 6, end + 10, b, head, "Cross entropy gradient")
    set_range(end + 10, end + 13, b, head, "Tied projection gradients")
    set_range(end + 13, end + 15, b, norm, "Final norm and expert boundary", 8)
    for l, p in enumerate(prep):
        layer = 8 - l
        # Anchor offsets at the first kernel after weight packing. New
        # schedules check membership inside the route gradient before
        # packing. Older traces compute it after packing or after dH.
        route_first = "RouteFromIndex" in names[p - 1]
        p -= int(route_first)
        middle = [("Preparetokens", "Gather and pack dY and X"),
                  ("PingPong", "Down dX"), ("Derivative", "GLU derivative and pack")]
        if route_first or "RouteFromIndex" in names[p + 1]:
            middle.insert(0 if route_first else 1, ("RouteFromIndex", "Route weight gradient"))
        else:
            middle.append(("RoutedMovement", "Route weight gradient"))
        tail_ops = [
            ("PingPong", "Down dW"),
            ("PingPong", "Gate/up dX"),
            ("PingPong", "Gate/up dW"),
            ("TokenReduce", "Reduce dX"),
        ]
        if "TokenReduce" in names[p + 5]:
            tail_ops = [tail_ops[i] for i in (1, 3, 0, 2)]
        for j, key in enumerate(
            [
                "Portfolio",
                *(symbol for symbol, _ in middle),
                *(symbol for symbol, _ in tail_ops),
                "MetadataBackward",
            ]
        ):
            check(p - 1 + j, key)
        sequence(
            p - 1,
            b,
            exp,
            [
                "Transpose and pack weights",
                *(op for _, op in middle),
                *(op for _, op in tail_ops),
            ],
            layer,
        )
        set_range(p + 8, p + 9, b, route, "Routing metadata", layer)
        for i in range(p + 9, p + 24):
            set_range(
                i,
                i + 1,
                b,
                route,
                "Sinkhorn rows" if "FlatRows" in names[i] else "Sinkhorn columns",
                layer,
            )
        set_range(p + 24, p + 28, b, route, "Affinity nonlinearity", layer)
        set_range(p + 28, p + 31, b, route, "Affinity gradients", layer)
        set_range(p + 31, p + 33, b, route, "Normalization gradient", layer)
        set_range(p + 33, p + 36, b, route, "Projection gradients", layer)
        if vector:
            check(p + 36, "ResidualGrad")
            check(p + 46, "ResidualGrad")
            for j in (37, 38, 47, 48):
                check(p + j, "sum")
            for j, key in enumerate(
                (
                    "_project",
                    "_projection_dgrad",
                    "Backwardhk",
                    "Inversehk",
                    "VectorQuad",
                    "PingPong",
                    "PingPong",
                ),
                39,
            ):
                check(p + j, key)
            # In the supported graph the first operand is [tokens, 3D]
            # for dX and [3D, tokens] for dW. The GEMMs use separate streams.
            for j, shape in ((44, "o76802304"), (45, "o23047680")):
                if shape not in rows[p + j]["symbol"]:
                    raise ValueError(f"Unexpected QKV gradient operand at {p + j}")
            set_range(
                p + 36, p + 39, b, norm, "Pre-router norm and residual gradient", layer
            )
            sequence(
                p + 39,
                b,
                att,
                [
                    "Output dW",
                    "Output dX and packing",
                    "MXFP8 attention core",
                    "Inverse RoPE and QK norm",
                    "QKV vector pack",
                    "QKV dX",
                    "QKV dW",
                ],
                layer,
            )
            set_range(
                p + 46,
                p + 49,
                b,
                norm,
                "Pre-attention norm and residual gradient",
                layer,
            )
            continue
        check(p + 36, "rms_norm_backward")
        set_range(
            p + 36, p + 38, b, norm, "Pre-router norm and residual gradient", layer
        )
        for j, key in enumerate(
            [
                "_project",
                "_projection_dgrad",
                "Backwardhk",
                "Inversehk",
                "Kernel2",
                "Kernel2",
                "cat_slice",
            ]
        ):
            check(p + 38 + j, key)
        sequence(
            p + 38,
            b,
            att,
            [
                "Output dW",
                "Output dX and packing",
                "MXFP8 attention core",
                "Inverse RoPE and QK norm",
                "QKV dW",
                "QKV dX",
                "QKV split gradient",
            ],
            layer,
        )
        set_range(
            p + 45,
            p + 47 + (layer == 1),
            b,
            norm,
            "Pre-attention norm and residual gradient",
            layer,
        )
    tail = p + (49 if vector else 48)
    if vector:
        for j in range(2):
            check(tail + j, "embedding_dense_backward")
        set_range(tail, tail + 2, b, head, "Tied embedding gradient")
        tail += 2
    check(tail, "slice_backward")
    set_range(tail, tail + 1, b, head, "Tied embedding gradient")
    set_range(tail + 1, tail + 33, "publish", "Publication", "Gradient copies")
    set_range(tail + 33, tail + 37, "metrics", "Metrics", "Accuracy")
    o = tail + 37
    if model_only:
        if len(rows) != o or any("phase" not in r for r in rows):
            raise ValueError("unmapped model nodes")
        return rows
    check(o, "multi_tensor")
    check(o + 59, "ExpertAdamW")
    check(o + 75, "amax")
    for i, j, op in [
        (0, 7, "Gradient norm"),
        (7, 12, "Clip small gradients"),
        (12, 16, "Small AdamW"),
        (16, 48, "Small parameter writeback"),
        (48, 59, "AdamW scalar setup"),
        (75, 81, "Refresh hybrid scales"),
    ]:
        set_range(o + i, o + j, u, "Optimizer", op)
    for j in range(16):
        set_range(
            o + 59 + j,
            o + 60 + j,
            u,
            "Optimizer",
            "Expert gate/up AdamW" if j % 2 == 0 else "Expert down AdamW",
            1 + j // 2,
        )
    if len(rows) != o + 81 or any("phase" not in r for r in rows):
        raise ValueError("unmapped graph nodes")
    return rows


def overlap_adjustment(launches, copies):
    """Split simultaneous QKV time equally while retaining each raw duration."""
    events = sorted((r["start"], r["end"], i) for i, r in enumerate(launches + copies))
    discount = defaultdict(float)
    gaps = 0
    for j, ((start, end, i), (other, stop, k)) in enumerate(itertools.pairwise(events)):
        if end <= other:
            gaps += other - end
            continue
        # This decoder supports just the two concurrent QKV products.
        if (
            k >= len(launches)
            or i >= len(launches)
            or stop < end
            or (j + 2 < len(events) and events[j + 2][0] < end)
            or not all("PingPong" in launches[t]["name"] for t in (i, k))
        ):
            raise ValueError("unexpected concurrent GPU work")
        for t in (i, k):
            discount[t] += (end - other) / 2000
    return discount, gaps / 1000


def trace(path, step_count=5):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        hw = dict(
            db.execute(
                "select name,smCount,l2CacheSize,memoryBandwidth,clockRate from TARGET_INFO_GPU"
            ).fetchone()
        )
        groups = defaultdict(list)
        for r in db.execute("""select k.start,k.end,k.correlationId,s.value as name,d.value as symbol,
           k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ,k.registersPerThread,k.dynamicSharedMemory
           from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName
           join StringIds d on d.id=k.demangledName order by k.start"""):
            groups[r["correlationId"]].append(r)
        if len(groups) != 2 * step_count:
            raise ValueError(f"expected {step_count} model and optimizer graph pairs")
        extra = defaultdict(list)
        for typ in ("MEMCPY", "MEMSET"):
            for r in db.execute(
                f"select * from CUPTI_ACTIVITY_KIND_{typ} order by start"
            ):
                extra[r["correlationId"]].append(
                    {
                        "start": r["start"],
                        "end": r["end"],
                        "size": r["bytes"],
                        "op": typ
                        if typ == "MEMSET"
                        else {1: "H2D", 8: "D2D"}[r["copyKind"]],
                    }
                )
        pairs = list(groups)
        steps = []
        template = None
        for i in range(0, len(pairs), 2):
            model, opt = pairs[i : i + 2]
            launches = groups[model] + groups[opt]
            copies = extra[model] + extra[opt]
            events = sorted((r["start"], r["end"]) for r in launches + copies)
            discount, gaps = overlap_adjustment(launches, copies)
            step = {
                "us": (events[-1][1] - events[0][0]) / 1000,
                "overlap_us": sum(discount.values()),
                "kernel_us": sum(r["end"] - r["start"] for r in launches) / 1000
                - sum(discount.values()),
            }
            for key in ("H2D", "D2D", "MEMSET"):
                subset = [e for e in copies if e["op"] == key]
                step[key] = [
                    len(subset),
                    sum(e["size"] for e in subset),
                    sum(e["end"] - e["start"] for e in subset) / 1000,
                ]
            step["gap_us"] = gaps
            accounted = (
                step["kernel_us"]
                + gaps
                + sum(step[k][2] for k in ("H2D", "D2D", "MEMSET"))
            )
            if abs(step["us"] - accounted) > 1e-5:
                raise ValueError("GPU activity does not account for the complete step")
            steps.append(step)
            sequence = [
                (
                    r["name"],
                    r["gridX"],
                    r["gridY"],
                    r["gridZ"],
                    r["blockX"],
                    r["blockY"],
                    r["blockZ"],
                )
                for r in launches
            ]
            if template is None:
                template = sequence
                rows = [
                    {
                        "index": j,
                        "name": r["name"],
                        "symbol": r["symbol"],
                        "backend": backend(r["name"]),
                        "grid": list(sequence[j][1:4]),
                        "block": list(sequence[j][4:]),
                        "regs": r["registersPerThread"],
                        "smem": r["dynamicSharedMemory"],
                        "samples": [],
                    }
                    for j, r in enumerate(launches)
                ]
            if sequence != template:
                raise ValueError("launch sequence changed between frozen replays")
            for j, r in enumerate(launches):
                raw = (r["end"] - r["start"]) / 1000
                rows[j].setdefault("raw_samples", []).append(raw)
                rows[j]["samples"].append(raw - discount[j])
        for r in rows:
            r["us"] = statistics.mean(r["samples"])
        label(rows)
        if any(
            r["raw_samples"] != r["samples"] and r["op"] not in ("QKV dX", "QKV dW")
            for r in rows
        ):
            raise ValueError("overlap outside QKV backward")
        return {"gpu": hw, "steps": steps, "rows": rows}


def summarize(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    result = []
    for key, g in groups.items():
        us = sum(r["us"] for r in g)
        record = dict(zip(keys, key))
        record.update(us=us, calls=len(g))
        with_counters = [r for r in g if "counters" in r]
        if with_counters:
            covered = sum(r["us"] for r in with_counters)
            record["covered_us"] = covered
            for col in with_counters[0]["counters"]:
                # In this multi-pass capture some node ratios are impossible.
                # Keep raw samples for diagnosis but exclude affected metrics.
                if col in ("occupancy", "short"):
                    continue
                if col in ("ncu_ns", "read", "write", "l2", "local_ld", "local_st"):
                    record[col] = sum(r["counters"][col] for r in with_counters)
                else:
                    record[col] = (
                        sum(r["counters"][col] * r["us"] for r in with_counters)
                        / covered
                    )
        result.append(record)
    return sorted(result, key=lambda r: -r["us"])


METRICS = dict(
    zip(
        [
            "ncu_ns",
            "read",
            "write",
            "l2",
            "dram",
            "l2_util",
            "sm",
            "tensor",
            "fma",
            "xu",
            "lsu",
            "issue",
            "occupancy",
            "long",
            "short",
            "barrier",
            "wait",
            "math",
            "not_selected",
            "local_ld",
            "local_st",
        ],
        [
            "gpu__time_duration.sum",
            "dram__bytes_op_read.sum",
            "dram__bytes_op_write.sum",
            "lts__t_bytes.sum",
            "dram__throughput.avg.pct_of_peak_sustained_elapsed",
            "lts__throughput.avg.pct_of_peak_sustained_elapsed",
            "sm__throughput.avg.pct_of_peak_sustained_elapsed",
            "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
            "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_elapsed",
            "sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_elapsed",
            "sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed",
            "sm__issue_active.avg.pct_of_peak_sustained_elapsed",
            "sm__warps_active.avg.pct_of_peak_sustained_active",
            "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
            "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
            "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
            "smsp__warp_issue_stalled_wait_per_warp_active.pct",
            "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct",
            "smsp__warp_issue_stalled_not_selected_per_warp_active.pct",
            "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
            "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
        ],
        strict=True,
    )
)


def read_ncu(path, traffic=False, *, only=None):
    import ast

    records = []
    with path.open() as stream:
        reader = csv.DictReader(stream)
        units = next(reader)
        for src in reader:
            values = {}
            for key, col in METRICS.items():
                if only is not None and key not in only:
                    continue
                if traffic and key not in ("read", "write"):
                    continue
                unit = (
                    "ns"
                    if key == "ncu_ns"
                    else "byte"
                    if key in ("read", "write", "l2")
                    else "sector"
                    if key.startswith("local")
                    else "%"
                )
                if units[col] != unit:
                    raise ValueError(f"Unexpected {col} unit {units[col]}")
                values[key] = float(src[col].replace(",", ""))
            records.append(
                {
                    "name": src["Kernel Name"],
                    "grid": list(ast.literal_eval(src["Grid Size"]))
                    if src["Grid Size"].startswith("(")
                    else None,
                    "block": list(ast.literal_eval(src["Block Size"]))
                    if src["Block Size"].startswith("(")
                    else None,
                    "counters": values,
                }
            )
    return records


def join(rows, counters, traffic=None):
    # Profiling unrolls the exact observed repair rounds, dropping the CUDA
    # graph predicates only. Verify each kernel identity and launch geometry.
    regular = [r for r in rows if r["op"] != "Repair condition"]
    if len(regular) != len(counters):
        raise ValueError(f"Expected {len(regular)} launches, got {len(counters)}")
    for i, (r, c) in enumerate(zip(regular, counters, strict=True)):
        if (
            r["name"] not in c["name"]
            or r["grid"] != c["grid"]
            or r["block"] != c["block"]
        ):
            raise ValueError(
                f"Launch {i} mismatch: {r['name'][:64]} {r['grid']} {r['block']} vs {c['name'][:90]} {c['grid']} {c['block']}"
            )
        r["counters"] = c["counters"].copy()
        if traffic is not None:
            t = traffic[i]
            if any(t[k] != c[k] for k in ("name", "grid", "block")):
                raise ValueError(f"Traffic mismatch at {i}")
            r["counters"].update(t["counters"])


def stats(values):
    import numpy as np

    return dict(
        zip(
            ("p50", "p95", "p99"),
            np.percentile(values, [50, 95, 99], axis=0).tolist(),
            strict=True,
        )
    )


def timing_series(root, timing):
    """Compact a long timeline to per-step operation times, in launch order."""
    checks = json.loads((root / "series.json").read_text())
    if any(checks[k] != timing[k] for k in ("arm", "route")):
        raise ValueError("timing series changed the recipe or frozen input")
    count = len(checks["model_update_step_ms"])
    series = trace(root / "series.sqlite", count)
    operations = {}
    for r in series["rows"]:
        key = "/".join(r[k] for k in ("phase", "component", "op"))
        totals = operations.setdefault(key, [0.0] * count)
        for i, value in enumerate(r["samples"]):
            totals[i] += value
    return {"checks": checks, "steps": series["steps"], "operation_us": operations}


def build(root):
    report = trace(root / "model.sqlite")
    rows = report["rows"]

    def read(name):
        return json.loads((root / (name + ".json")).read_text())

    timing = report["timing"] = read("timing")
    report["step_ms"] = stats(timing["model_update_step_ms"])
    report["wall_ms"] = stats([w["total_ms"] for w in timing["windows"]])
    report["cpu_ms"] = stats([w["cpu_ms"] for w in timing["windows"]])
    report["rounds"] = stats([sum(w["rounds"]) for w in timing["windows"]])
    report["trace_us"] = statistics.mean(s["us"] for s in report["steps"])
    vector = timing.get("arm") == "D"
    if vector != any(r["op"] == "QKV vector pack" for r in rows):
        raise ValueError("QKV dispatch does not match the timed recipe")
    if vector:
        timeline = read("modelmem")
        if timeline["route"] != timing["route"] or timeline["arm"] != "D":
            raise ValueError("timeline changed the frozen recipe, route or loss")
        report["checks"] = {"timeline": timeline}
        if (root / "series.json").exists():
            report["series"] = timing_series(root, timing)
        if (root / "stable.json").exists():
            stable = read("stable")
            for key in ("arm", "route", "window_digest"):
                if stable[key] != timing[key]:
                    raise ValueError(f"second timing run changed {key}")
            report["stable"] = stable
    else:
        report["shared"] = {}
        for name in ("mem", "saved", "quick", "bf16"):
            s = read("shared_" + name)
            report["shared"][name] = {
                "samples": s["forward_backward_total_ms"],
                "ms": stats(s["forward_backward_total_ms"]),
            }
        report["shared_pair"] = read("shared_pair")
        report["shared_fixed_counters"] = read_ncu(root / "sharedcounts.csv")
    report["graph_counters"] = read_ncu(root / "flatwhole.csv")
    for name in ("unrolled", "flatwhole", "traffic"):
        check = report.setdefault("checks", {})[name] = read(name)
        if check["route"] != timing["route"] or check.get("arm") != timing.get("arm"):
            raise ValueError(f"{name} changed the frozen route or loss")
    join(rows, read_ncu(root / "nodes.csv"), read_ncu(root / "traffic.csv", True))
    report["pressure_us"] = {}
    for threshold in (60, 70, 80):
        bins = defaultdict(float)
        for r in rows:
            if "counters" in r:
                key = (
                    "+".join(
                        k
                        for k in ("dram", "tensor", "l2_util")
                        if r["counters"][k] >= threshold
                    )
                    or "mixed"
                )
                bins[key] += r["us"]
        report["pressure_us"][threshold] = dict(bins)
    for k, keys in {
        "phase": ["phase"],
        "component": ["phase", "component"],
        "backend": ["backend"],
        "implementation": ["phase", "backend"],
        "kernels": ["phase", "component", "op", "backend"],
        "operations": ["phase", "component", "op"],
        "layer": ["layer", "phase", "component"],
    }.items():
        report[k] = summarize(rows, keys)
        if abs(sum(r["us"] for r in report[k]) - sum(r["us"] for r in rows)) > 1e-4:
            raise ValueError(f"Time mismatch in {k}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = build(args.root)
    args.output.write_bytes(
        gzip.compress(
            json.dumps(report, allow_nan=False, separators=(",", ":")).encode(), mtime=0
        )
    )
