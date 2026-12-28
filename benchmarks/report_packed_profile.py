"""Attribute a 100-sequence packed encoder trace. Fail closed on schedule drift."""

import csv
import itertools
import re
import sqlite3
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from .sparse_sequence_report import attribute
from .sparse_stack_report import backend


def short(n):
    return re.sub(r"^kernel_cutlass_(?:kernel_)?(?:rtxkernels\w+?(?=[A-Z]))?", "", n)


def load_trace(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = [
            {
                "start": s,
                "end": e,
                "ns": 0,
                "g": g,
                "name": short(n),
                "backend": "RTX Triton"
                if n in {"inverse_rms", "pack_both", "norm_dx", "norm_dx_dgain_part", "norm_dgain_part", "norm_dgain_sum"}
                else backend(n),
                "grid": (x, y, z),
                "block": (b, c, d),
                "regs": r,
                "smem": m,
            }
            for s, e, g, n, x, y, z, b, c, d, r, m in db.execute("""select start,end,correlationId,s.value,gridX,gridY,gridZ,
                blockX,blockY,blockZ,registersPerThread,dynamicSharedMemory from CUPTI_ACTIVITY_KIND_KERNEL k
                join StringIds s on s.id=k.shortName order by start""")
        ]
        extra = [
            {"start": s, "end": e, "ns": 0, "name": kind, "bytes": size}
            for kind in ("MEMSET", "MEMCPY")
            for s, e, size in db.execute(f"select start,end,bytes from CUPTI_ACTIVITY_KIND_{kind}")
        ]
    bounds = [i - 5 for i, r in enumerate(rows) if "fused_embedding_0" in r["name"]] + [len(rows)]
    assert bounds[0] == 0 and len(bounds) > 1
    for i, j in itertools.pairwise(bounds):
        kernels = rows[i:j]
        copies = [x for x in extra if kernels[0]["start"] <= x["start"] < kernels[-1]["end"]]
        label(kernels)
        for x in copies:
            x.update(phase="Auxiliary", part="Copies and clears", op=x["name"])
        idle = attribute(kernels + copies)
        yield kernels, copies, idle


def label(rows):
    names = [r["name"] for r in rows]

    def hit(key):
        return [i for i, n in enumerate(names) if n.startswith(key)]

    def tag(i, j, phase, part, op):
        assert i < j <= len(rows)
        for r in rows[i:j]:
            assert "phase" not in r
            r.update(phase=phase, part=part, op=op)

    f = "Forward"
    b = "Backward"
    fwd, bwd = hit("inverse_rms"), hit("norm_dgain_sum")
    assert len(fwd) == len(bwd) == 12 and fwd[0] == 6
    # Anchor the projection offsets two launches past the start of prenorm
    # even when dX and the partial gain reduction share that first launch.
    fused_norm = names[bwd[0] - 1] == "norm_dx_dgain_part"
    if fused_norm:
        assert all(names[i - 1] == "norm_dx_dgain_part" for i in bwd)
        bwd = [i + 1 for i in bwd]
    single = not names[fwd[0] + 10].startswith("Forwardhk")
    joint = not single and names[bwd[0] - 19].startswith("Backwardhk")
    skip = 7 if single else int(joint)
    # 64-column panels need eight additional GEMM/reduction pairs.
    extra = 16 if names[fwd[1] - 42].startswith("rows_Peaks") else 0
    tag(0, 6, f, "Other", "Inputs and embedding")
    for l, t in enumerate(fwd):
        end = fwd[l + 1] - 1 if l < 11 else bwd[0] - 120 + skip - extra
        assert names[t + 6].startswith("Forwardhk") and (single or names[t + 10].startswith("Forwardhk"))
        assert names[end - 25 - extra].startswith("rows_Peaks") and names[end - 5].startswith("rows_Peaks")
        tag(t, t + 2, f, "Attention", "Pre-norm and dual packing")
        tag(t + 2, t + 3, f, "Attention", "QKV projection")
        for i in range(t + 3, t + (7 if single else 11), 4):
            tag(i, i + 3, f, "Attention", "QK norm, RoPE and QKV packing")
            tag(i + 3, i + 4, f, "Attention", "MXFP8 attention")
        if single:
            t -= 5  # second pack, attention and output join absent
        else:
            assert "cat" in names[t + 11]
            tag(t + 11, t + 12, f, "Attention", "Join attention outputs")
        assert "rms" in names[t + 14]
        tag(t + 12, t + 14, f, "Attention", "Output projection and packing")
        tag(t + 14, t + 15, f, "Norm and residual", "FFN pre-norm and residual")
        tag(t + 15, t + 21, f, "Router", "Affinity and logits")
        tag(t + 21, t + 31, f, "Router", "Per-sequence Sinkhorn")
        tag(t + 31, t + 33, f, "Router", "Finite checks")
        fused = names[t + 36].startswith("ByteQuantileKernel")
        finish = t + (45 if fused else 53)
        assert fused or names[t + 36].startswith("QuantileKernel")
        assert names[finish - 1].startswith(("ByteQuantileKernel", "QuantileKernel"))
        for i in range(t + 33, finish):
            op = (
                "QB column quantiles"
                if "QuantileKernel" in names[i] and "Warp" not in names[i]
                else "QB row quantiles"
                if "WarpQuantile" in names[i]
                else "QB price arithmetic"
            )
            tag(i, i + 1, f, "Router", op)
        repair = names.index(next(n for n in names[finish:] if n.startswith("ConditionKernel")), finish)
        meta = end - 28 - extra
        assert names[meta].startswith("StableMetadata") and names[
            meta - 5 if l == 0 else meta - 4
        ].startswith("Condition")
        tag(finish, repair, f, "Router", "Initial assignments")
        tag(repair, meta - (4 if l == 0 else 3), f, "Router", "Quota repair")
        tag(meta - (4 if l == 0 else 3), end - 25 - extra, f, "Router", "Checks and metadata")
        tag(end - 25 - extra, end - 22 - extra, f, "Routed experts", "Peaks, scatter and packing")
        tag(end - 22 - extra, end - 21 - extra, f, "Routed experts", "Gate/up and SiTU")
        for i in range(end - 21 - extra, end - 5, 2):
            tag(i, i + 1, f, "Routed experts", "Down projection")
            tag(i + 1, i + 2, f, "Routed experts", "Weighted combine")
        tag(end - 5, end - 2, f, "Shared expert", "Activation and weight prep")
        tag(end - 2, end, f, "Shared expert", "Gate/up, SiTU and down")
        if l < 11:
            tag(end, end + 1, f, "Norm and residual", "Expert and residual addition")
    tag(end, end + 5, f, "Other", "Final norm, head, loss and metrics")
    tag(end + 5, bwd[0] - 108 + skip - extra, b, "Other", "Head and final norm backward")
    for l, t in enumerate(bwd):
        t += skip  # align the portion before the first attention backward
        assert names[t - 20].startswith("Backwardhk") and (single or names[t - 15].startswith("Backwardhk"))
        assert single or joint or "slice_backward" in names[t - 9]
        assert names[t - 54].startswith("MetadataBackward") and names[t - 56].startswith("PingPong")
        assert names[t - 29].startswith("triton_per_fused__fused_rms")
        assert names[t - skip - 2] == ("norm_dx_dgain_part" if fused_norm else "norm_dx")
        t -= extra
        assert "TokenTile" in names[t - 86]
        if l == 0:
            tag(t - 108, t - 107, b, "Other", "RNG state")
        else:
            tag(t - 107, t - 106, b, "Norm and residual", "Residual gradients")
        tag(t - 107 + int(l > 0), t - 88, b, "Shared expert", "SiTU recompute, packing and gradients")
        assert names[t - 82].startswith("PingPong") and names[t - 79].startswith("Hidden")
        assert names[t - 78].startswith("Derivative")
        tag(t - 88, t - 82, b, "Routed experts", "dY preparation and partner packing")
        tag(t - 82, t - 81, b, "Routed experts", "Down weight gradient")
        tag(t - 81, t - 79, b, "Routed experts", "Packed gather")
        tag(t - 79, t - 78, b, "Routed experts", "Hidden gradient")
        tag(t - 78, t - 76, b, "Routed experts", "SiTU derivative and route gradient")
        tag(t - 76, t - 72, b, "Routed experts", "SiTU gradient scales and packing")
        t += extra
        for i in range(t - 72 - extra, t - 56, 2):
            assert names[i].startswith("PingPong") and names[i + 1].startswith("TokenReduce")
            tag(i, i + 1, b, "Routed experts", "Gate/up input gradient")
            tag(i + 1, i + 2, b, "Routed experts", "Input gradient reduction")
        tag(t - 56, t - 55, b, "Routed experts", "Gate/up weight gradient")
        tag(t - 55, t - 53, b, "Router", "Metadata gradient")
        tag(t - 53, t - 43, b, "Router", "Per-sequence Sinkhorn")
        tag(t - 43, t - 31, b, "Router", "Affinity and logit gradients")
        tag(t - 31, t - 30, b, "Norm and residual", "FFN gradient addition")
        tag(t - 30, t - 29, b, "Router", "Affinity and logit gradients")
        tag(t - 29, t - 27, b, "Norm and residual", "FFN pre-norm and residual")
        tag(t - 27, t - 23, b, "Attention", "Output gradient packing")
        tag(t - 23, t - 21, b, "Attention", "Output projection GEMMs")
        for i in range(t - 21, t - (16 if single else 11), 5):
            tag(i, i + 1, b, "Attention", "Attention gradient preparation")
            tag(i + 1, i + 2, b, "Attention", "MXFP8 attention")
            tag(i + 2, i + 5, b, "Attention", "Inverse RoPE and QK norm")
        t -= skip
        if single:
            assert "cat" in names[t - 8]
            tag(t - 9, t - 8, b, "Attention", "QKV gradient packing")
            tag(t - 8, t - 7, b, "Attention", "Join QKV gradients")
            tag(t - 7, t - 4, b, "Attention", "QKV gradient packing")
        elif joint:
            assert all("fused_add" in n for n in names[t - 10 : t - 8])
            tag(t - 10, t - 8, b, "Attention", "QK gain gradient sums")
            tag(t - 8, t - 4, b, "Attention", "QKV gradient packing")
        else:
            tag(t - 11, t - 8, b, "Attention", "Join QKV gradients")
            tag(t - 8, t - 4, b, "Attention", "QKV gradient packing")
        tag(t - 4, t - 2, b, "Attention", "QKV projection GEMMs")
        tag(t - 2, t + 1 - int(fused_norm), b, "Attention", "QKV pre-norm gradients")
    t -= int(fused_norm)
    tag(t + 1, t + 5, b, "Other", "Embedding gradient")
    assert rows[t + 4]["g"] == rows[t]["g"] and rows[t + 5]["g"] != rows[t]["g"]
    main = max({r["g"] for r in rows[t + 5 :]}, key=lambda g: sum(r["g"] == g for r in rows[t + 5 :]))
    for i in range(t + 5, len(rows)):
        name = names[i]
        if rows[i]["g"] < main:
            op = "Global norm and clipping"
        elif rows[i]["g"] > main:
            op = "AdamW and overflow checks"
        elif "FullMomentum" in name:
            op = "Momentum"
        elif "MuonPack" in name or "Publication" in name:
            op = "Expert update and publication"
        elif "BF16Apply" in name:
            op = "Apply polynomial"
        elif "SymGram" in name:
            op = "Gram and polynomial"
        elif "Normalize" in name or "reduce_kernel" in name:
            op = "Normalization"
        elif "Kernel2" in name or "FullPublish" in name:
            op = "Other Muon GEMMs and publish"
        else:
            op = "Other update kernels"
        tag(i, i + 1, "Optimizer", "Optimizer", op)


def summarize(path, out):
    out.mkdir(exist_ok=True, parents=True)
    traces = list(load_trace(path))
    stats = defaultdict(lambda: [0] * len(traces))
    counts = defaultdict(int)
    detail = defaultdict(lambda: [0, 0])
    for i, (rows, copies, idle) in enumerate(traces):
        stats["Auxiliary", "Idle", "Device gaps"][i] = idle
        for r in rows + copies:
            key = r["phase"], r["part"], r["op"]
            stats[key][i] += r["ns"]
            counts[key] += 1
            if "regs" in r:
                k = (*key, r["name"], r["backend"], *r["grid"], *r["block"], r["regs"], r["smem"])
                detail[k][0] += 1
                detail[k][1] += r["ns"]
        assert abs(sum(v[i] for v in stats.values()) - (rows[-1]["end"] - rows[0]["start"])) < 10
    total = sum(map(sum, stats.values()))
    with (out / "operations.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "phase",
                "component",
                "operation",
                "launches_per_step",
                "mean_ms",
                "step_pct",
                *[f"step_{i + 1}_ms" for i in range(len(traces))],
            ]
        )
        for k, v in sorted(stats.items(), key=lambda kv: -sum(kv[1])):
            w.writerow(
                [
                    *k,
                    counts[k] / len(traces),
                    round(statistics.mean(v) / 1e6, 6),
                    round(sum(v) * 100 / total, 5),
                    *[round(x / 1e6, 6) for x in v],
                ]
            )
    with (out / "kernels.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "phase",
                "component",
                "operation",
                "kernel",
                "backend",
                "grid_x",
                "grid_y",
                "grid_z",
                "block_x",
                "block_y",
                "block_z",
                "registers_per_thread",
                "smem_bytes",
                "launches_per_step",
                "mean_ms_per_step",
            ]
        )
        for k, (c, ns) in sorted(detail.items(), key=lambda kv: -kv[1][1]):
            w.writerow([*k, c / len(traces), round(ns / len(traces) / 1e6, 6)])
    print(len(traces), sum(len(x[0]) for x in traces), len(stats), len(detail), total / len(traces) / 1e6)


if __name__ == "__main__":
    summarize(Path(sys.argv[1]), Path(sys.argv[2]))
