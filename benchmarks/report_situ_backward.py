"""Attribute dense SiTU graph nodes and verify the Nsight counter join."""

import argparse
import ast
import csv
import json
import sqlite3
from collections import defaultdict
from pathlib import Path
from statistics import median

from .sparse_stack_report import METRICS

EXTRA = {
    "reg": "launch__registers_per_thread",
    "bank_ld": "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "bank_st": "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
}


def counters(path):
    with path.open() as f:
        data = csv.DictReader(f)
        next(data)
        for row in data:
            yield (
                row["Kernel Name"],
                ast.literal_eval(row["Grid Size"]),
                ast.literal_eval(row["Block Size"]),
                {
                    k: float(row[v].replace(",", ""))
                    for k, v in {**METRICS, **EXTRA}.items()
                },
            )


def forward_label(name, seen, shape, grid):
    if "rows_Peaks" in name:
        return "joint peaks and equalization"
    if "finish_Peaks" in name:
        return "GEMM factors"
    if "situ_edenPrepare" in name:
        m, k, h = shape
        i = seen["prepare"]
        seen["prepare"] += 1
        op, items = (
            ("X pack", m * k),
            ("gate_up pack", 2 * h * k),
            ("down pack", k * h),
        )[i]
        if grid[0] != items // 1024:
            raise ValueError(f"Unexpected forward preparation grid {op}: {grid}")
        return op
    if "situ_edenFused" in name or "situ_eden_gateGate" in name:
        return "gate_up GEMM + SiTU + hidden pack"
    if "PingPongGemm" in name:
        return "down GEMM"
    if "amax" in name:
        return "equalization and maxima"
    if name.startswith("triton_poi"):
        return "factors"
    raise ValueError(name)


def label(name, seen, joint, shape):
    if "GradientPeaks" in name:
        return "paired gradient peaks"
    if "situ_eden_adjointHidden" in name:
        return "dHidden GEMM"
    if "Derivativedirection" in name:
        seen["strips"] += 1
        return {"x": "dX rotation", "w": "dW rotation"}[
            name.split("Derivativedirection", 1)[1][0]
        ]
    if "PingPongGemm" in name:
        # Inductor can reorder independent dX and gate/up dW launches.
        m, k, h = shape
        seen["PingPongGemm"] += 1
        for op, rows, inner in (
            ("down dW", k, m),
            ("dX", m, 2 * h),
            ("gate_up dW", 2 * h, m),
        ):
            if name.split("gmemalign16o", 1)[1].startswith(f"{rows}{inner}1{inner}1"):
                return op
        raise ValueError(f"Unknown GEMM extent for {shape}")

    if "situ_edenFused" in name:
        return "adjoint"
    for marker, options in (
        ("situ_edenPrepare", ("dY transpose", "Z", "dY row", "down", "gate_up", "X")),
    ):
        if marker in name:
            idx = seen[marker]
            seen[marker] += 1
            key = options[idx]
            if key in ("Z", "down", "gate_up", "X"):
                key += " partner" + (" + scales" if joint else "")
            return key
    if "PosthocScale" in name:
        return "scale rounding"
    if "amax" in name:
        return "scale reductions"
    if "rand" in name or "distribution_elementwise" in name:
        return "RNG and signs"
    if "triton_poi" in name:
        return "factors"
    raise ValueError(name)


def _check_preparation(op, blocks, case):
    """Check launch identities against the actual operand and scale tile counts."""
    m, k, h = case["shape"]
    plan = case["plan"]
    scale_blocks = 512 if plan.get("pack_scales") else 128
    if op == "dY row":
        expected = m * k // 512
    elif op == "dY transpose":
        cols = (
            int(plan["dy_tile"].split("x")[0])
            if plan.get("dy_tile")
            else plan.get("dy_cols", 8)
        )
        expected = m * k // (128 * cols)
    else:
        key, elements, grad_elements = {
            "Z": ("z_tile", m * h, m * k),
            "down": ("down_tile", k * h, m * k),
            "gate_up": ("gu_tile", 2 * h * k, 2 * m * h),
            "X": ("x_tile", m * k, 2 * m * h),
        }[op.split()[0]]
        cols = (
            int(plan[key].split("x")[0])
            if plan.get(key)
            else plan.get("transpose_cols", 8)
        )
        expected = elements // (128 * cols)
        if plan.get("joint_round"):
            expected += min(1024, grad_elements // (16 * scale_blocks))
    if expected != blocks:
        raise ValueError(f"Unexpected grid for {op}: {blocks} vs {expected}")


def collect(timeline, counts, events=None):
    meta = json.loads(timeline.with_suffix(".json").read_text())
    counter_meta = counts.with_suffix(".json")
    for sidecar in (counter_meta if counter_meta.exists() else None, events):
        if sidecar:
            for a, b in zip(meta, json.loads(sidecar.read_text()), strict=True):
                if any(a[k] != b[k] for k in ("arm", "shape", "plan")):
                    raise ValueError(f"Schedule mismatch in {sidecar}")
    c = sqlite3.connect(f"file:{timeline}?mode=ro", uri=True)
    graphs = [
        x[0]
        for x in c.execute(
            "select distinct graphId from CUPTI_ACTIVITY_KIND_KERNEL where graphId is not null order by graphId"
        )
    ]
    src = iter(counters(counts))
    results = []
    for case, fwd, bwd in zip(meta, graphs[::2], graphs[1::2], strict=True):
        if case["arm"] != "eden":
            continue
        phases = {}
        gaps = {}
        for graph in [fwd, bwd]:
            by_id = defaultdict(list)
            for row in c.execute(
                """select graphNodeId,v.value,end-start,gridX,gridY,gridZ,blockX,blockY,blockZ,registersPerThread,dynamicSharedMemory,start,end,streamId
            from CUPTI_ACTIVITY_KIND_KERNEL a join StringIds v on a.shortName=v.id where graphId=? order by graphNodeId,start""",
                (graph,),
            ):
                by_id[row[0]].append(row)
            if graph == bwd:
                for _ in range(2):
                    if "FillFunctor" not in next(src)[0]:
                        raise ValueError("Unexpected graph RNG setup")
            seen = defaultdict(int)
            nodes = []
            for j, values in enumerate(by_id.values()):
                name, grid, block, metrics = next(src)
                v = values[0]
                if len(values) != 12 or any(
                    r[1] != v[1] or r[3:9] != v[3:9] for r in values
                ):
                    raise ValueError(f"Unstable node {graph}:{j}")
                if (
                    v[1] not in name
                    or v[3:6] != grid
                    or v[6:9] != block
                    or metrics["reg"] != v[9]
                ):
                    raise ValueError(
                        (graph, j, v, name[:90], grid, block, metrics["reg"])
                    )
                op = (
                    forward_label(v[1], seen, case["shape"], grid)
                    if graph == fwd
                    else label(
                        v[1],
                        seen,
                        case["plan"].get("joint_round", False),
                        case["shape"],
                    )
                )
                if graph == bwd and "situ_edenPrepare" in v[1]:
                    _check_preparation(op, grid[0], case)
                nodes.append(
                    dict(
                        index=j,
                        op=op,
                        name=v[1].split("_object")[0],
                        grid=grid,
                        block=block,
                        smem=v[10],
                        us=median(r[2] for r in values) / 1000,
                        **metrics,
                    )
                )
            if graph == fwd and seen["prepare"] != 3:
                raise ValueError("Expected three forward operands")
            if len({r[-1] for rows in by_id.values() for r in rows}) != 1:
                raise ValueError("Expected one replay stream per graph")
            gaps["forward" if graph == fwd else "backward"] = (
                median(
                    max(r[-2] for r in replay)
                    - min(r[-3] for r in replay)
                    - sum(r[2] for r in replay)
                    for replay in zip(*by_id.values(), strict=True)
                )
                / 1000
            )
            phases[graph] = nodes
        assert seen["strips"] == (
            2 if case["plan"].get("adjoint_path") == "strips" else 0
        )
        assert seen["situ_edenPrepare"] == 6 and seen["PingPongGemm"] == 3
        results.append(
            {
                "shape": case["shape"],
                "plan": case["plan"],
                "live_delta": case["live_delta"],
                "peak_delta": case["peak_delta"],
                "median_inter_node_gap_us": gaps,
                "forward": phases[fwd],
                "nodes": phases[bwd],
            }
        )
    assert next(src, None) is None
    c.close()
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("timeline", type=Path)
    p.add_argument("counts", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--events", type=Path, help="Check the uninstrumented timing schedules"
    )
    args = p.parse_args()
    results = collect(args.timeline, args.counts, args.events)
    args.output.write_text(json.dumps(results, allow_nan=False, indent=2) + "\n")
    for row in results:
        nodes = row["nodes"]
        groups = defaultdict(float)
        for node in nodes:
            name = node["op"]
            group = (
                "partner"
                if "partner" in name
                else "dY"
                if name.startswith("dY")
                else "adjoint"
                if name in ("dHidden GEMM", "dX rotation", "dW rotation")
                else "GEMM"
                if "dW" in name or name == "dX"
                else "adjoint"
                if name == "adjoint"
                else "other"
            )
            groups[group] += node["us"]
        print(
            row["shape"],
            len(nodes),
            {k: round(v, 1) for k, v in groups.items()},
            round(sum(x["l2"] for x in nodes) / 1e6, 2),
        )


if __name__ == "__main__":
    main()
