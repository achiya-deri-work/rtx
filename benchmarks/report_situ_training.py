"""Break down the six-layer 252M reference traces by GPU execution time.

Validate phase attribution via runtime correlation IDs and reject unexpected
compiled layouts.
"""

import argparse
import csv
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path


def labels(kernels, phase, nv, parallel):
    names = [k["name"] for k in kernels]
    if phase not in ("forward", "backward"):
        return [phase] * len(names)
    result = [None] * len(names)

    def check(i, token):
        if token not in names[i]:
            raise ValueError((phase, i, token, names[i]))

    def fill(a, b, component):
        if not 0 <= a < b <= len(names) or any(result[a:b]):
            raise ValueError((a, b, component))
        result[a:b] = [component] * (b - a)

    def six(token):
        hits = [i for i, n in enumerate(names) if token in n]
        if len(hits) != 6:
            raise ValueError((token, len(hits)))
        return hits

    if phase == "forward":
        for flash, shared in zip(
            six("flash_fwd_kernel"), six("rows_Peaksk768_h768"), strict=True
        ):
            check(flash - 5, "Kernel2")
            check(flash + 2, "Kernel2")
            check(flash + 10, "sinkhorn_execute")
            check(flash + 11, "SinkhornKernel")
            schedule = flash + (30 if parallel else 25)
            check(schedule - 3, "SinkhornKernel")
            check(schedule, "arange_mul_remainder")
            routed = shared - (9 if nv else 14)
            check(routed, "rows_Peaksk768_h128" if nv else "amax")
            check(routed - 1, "StableMetadata" if parallel else "scatter_gather")
            conditions = [
                i for i in range(schedule, routed) if "ConditionKernel" in names[i]
            ]
            repair, meta = conditions[0], conditions[-1] + 1
            check(shared - 1, "TokenReduce")
            check(shared + 6, "PingPongGemm")
            fill(flash - 6, flash - 5, "residual_norm")
            fill(flash - 5, flash - 4, "projections")
            fill(flash - 4, flash, "qk_layout_rope")
            fill(flash, flash + 1, "attention_core")
            fill(flash + 1, flash + 3, "projections")
            fill(flash + 3, flash + 4, "residual_norm")
            fill(flash + 4, flash + 11, "router_affinity")
            fill(flash + 11, schedule - 2, "sinkhorn")
            fill(schedule - 2, schedule, "router_metadata")
            fill(schedule, repair, "qb")
            fill(repair, meta, "repair")
            fill(meta, routed, "router_metadata")
            fill(routed, shared, "routed")
            fill(shared, shared + 7, "shared")
        check(shared + 8, "Kernel2")
        check(shared + 10, "nll_loss")
        fill(shared + 7, shared + 8, "residual_norm")
        fill(shared + 8, shared + 11, "head_embedding")
    else:
        fill(0, 3, "head_embedding")
        start = 3
        for shared, end, flash in zip(
            [
                i
                for i, k in enumerate(kernels)
                if "fused_rand" in k["name"] and k["gridX"] == 2305
            ],
            six("TokenReduce"),
            six("flash_bwd_dot"),
            strict=True,
        ):
            routed = shared + 18
            rng = shared - int("distribution_elementwise" in names[shared - 1])
            check(rng - 1, "expand_mul_pow")
            check(routed, "fused_rand" if nv else "ExpertQuantPortfolio")
            transport = end + (2 if parallel else 6)
            affinity = transport + (15 if parallel else 10)
            check(end + 1, "MetadataBackward" if parallel else "index_put")
            check(transport, "FlatColumns" if parallel else "SinkhornKernel")
            check(affinity - 1, "FlatRows" if parallel else "SinkhornKernel")
            check(affinity, "sigmoid_backward")
            check(flash - 3, "Kernel2")
            check(flash - 4, "view")
            check(flash + 2, "flash_bwd_convert")
            check(flash + 11, "nvjet")
            check(flash + 13, "Kernel2")
            fill(start, rng, "residual_norm")
            fill(rng, routed, "shared")
            fill(routed, end + 1, "routed")
            fill(end + 1, transport, "router_metadata")
            fill(transport, affinity, "sinkhorn")
            fill(affinity, flash - 9, "router_affinity")
            fill(flash - 9, flash - 3, "residual_norm")
            fill(flash - 3, flash, "projections")
            fill(flash, flash + 3, "attention_core")
            fill(flash + 3, flash + 11, "qk_layout_rope")
            fill(flash + 11, flash + 14, "projections")
            start = flash + 14
        check(start, "embedding")
        fill(start, len(names), "head_embedding")
    if None in result:
        raise ValueError("Unclassified kernel")
    return result


def analyze(path, data):
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    groups = defaultdict(list)
    for kind in ("KERNEL", "MEMCPY", "MEMSET"):
        table = "CUPTI_ACTIVITY_KIND_" + kind
        spec = (
            "s.value AS name,gridX,gridY,gridZ,blockX,blockY,blockZ"
            if kind == "KERNEL"
            else f"'{kind}' AS name"
        )
        join = "JOIN StringIds s ON k.shortName=s.id" if kind == "KERNEL" else ""
        rows = list(
            db.execute(f"""
          SELECT k.start, k.end, r.start AS launch,n.text AS phase,{spec}
          FROM {table} k {join}
          LEFT JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON k.correlationId=r.correlationId
          LEFT JOIN NVTX_EVENTS n ON r.start BETWEEN n.start AND n.end AND n.text LIKE 'step%/%'
          ORDER BY k.start
        """)
        )
        if (
            any(r["phase"] is None for r in rows)
            or len(rows) != db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        ):
            raise ValueError("Incomplete or ambiguous NVTX join")
        for r in rows:
            groups[r["phase"]].append(r)
    db.close()
    detail = defaultdict(Counter)
    samples = []
    previous = 0
    for i, times in enumerate(data["ms"]):
        step = {}
        for phase, ms in zip(data["phases"][:-1], times[:-1], strict=True):
            records = groups.pop(f"step{i}/{phase}")
            ks = [r for r in records if r["name"] not in ("MEMCPY", "MEMSET")]
            parts = labels(
                ks,
                phase,
                data["meta"]["mode"] == "hidden",
                data.get("parallel_router", False),
            )
            busy = Counter()
            late = 0
            first = min(r["start"] for r in records)
            last = first
            rows = sorted(
                zip(
                    records, parts + ["memory"] * (len(records) - len(ks)), strict=True
                ),
                key=lambda p: p[0]["start"],
            )
            if first < previous:
                raise ValueError("Phases overlap")
            for r, label in rows:
                # Count the union across streams. Earlier start gets overlap.
                if r["start"] > last:
                    late += max(0, r["launch"] - last)
                duration = max(0, r["end"] - max(last, r["start"]))
                busy[label] += duration
                last = max(last, r["end"])
                shape = (
                    tuple(
                        r[k]
                        for k in (
                            "gridX",
                            "gridY",
                            "gridZ",
                            "blockX",
                            "blockY",
                            "blockZ",
                        )
                    )
                    if label != "memory"
                    else ("",) * 6
                )
                key = (phase, label, r["name"], *shape)
                detail[key].update(count=1, ns=r["end"] - r["start"], union_ns=duration)
            previous = last
            step[phase] = {
                "event_ms": ms,
                "kernels": len(ks),
                "activities": len(rows),
                "busy_ms": {k: v / 1e6 for k, v in busy.items()},
                "gap_ms": (last - first - sum(busy.values())) / 1e6,
                "late_launch_ms": late / 1e6,
            }
        samples.append(step)
    if groups:
        raise ValueError("Unexpected NVTX ranges")
    return samples, detail


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    summary = {}
    rows = []
    for variant in ("ns_hidden", "ns_fused_mx", "opt_hidden", "opt_fused_mx"):
        mode = variant.split("_", 1)[1]
        source = args.source.resolve() / variant
        data = json.loads(source.with_suffix(".json").read_text())
        if data["meta"]["mode"] != mode or data["capture"] != "timeline":
            raise ValueError(mode)
        if any(
            data.get(key, False) != variant.startswith("opt_")
            for key in ("parallel_router", "flat_adamw")
        ):
            raise ValueError("Unexpected profiling controls")
        samples, detail = analyze(source.with_suffix(".sqlite"), data)
        summary[variant] = samples
        for key, d in detail.items():
            rows.append(
                (
                    variant,
                    *key,
                    d["count"],
                    d["ns"] / 1e6 / len(samples),
                    d["union_ns"] / 1e6 / len(samples),
                )
            )
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / "trace.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (args.output / "operations.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "mode",
                "phase",
                "component",
                "kernel",
                "gx",
                "gy",
                "gz",
                "bx",
                "by",
                "bz",
                "count_total",
                "sum_ms_per_step",
                "union_ms_per_step",
            ]
        )
        w.writerows(rows)
    if (args.source / "sink.csv").exists():
        from .report_situ_backward import counters

        launches = list(counters(args.source / "sink.csv"))
        if len(launches) != 54 or not all("routing_" in name for name, *_ in launches):
            raise ValueError(
                "Expected the 22 default and 32 parallel Sinkhorn launches"
            )
        with (args.output / "transport.csv").open("w") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(
                ["schedule", "phase", "kernel", "grid", "block", *launches[0][-1]]
            )
            for i, (name, grid, block, metrics) in enumerate(launches):
                phase = "forward" if i < 12 or 22 <= i < 39 else "backward"
                w.writerow(
                    [
                        "default" if i < 22 else "parallel",
                        phase,
                        name,
                        grid,
                        block,
                        *metrics.values(),
                    ]
                )


if __name__ == "__main__":
    main()
