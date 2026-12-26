"""Partition E32 CUDA graph busy time across both precision formats."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .report_e32_route_overlap import costs, verify
from .report_e32_traces import clean, graphs, write
from .report_masked_profile import interval


def profile(call, arm, *, detail=False):
    nv = arm.startswith("nv")
    names = [clean(r[3]) for r in call]

    def find(s):
        return [i for i, n in enumerate(names) if s in n]

    def six(s):
        indices = find(s)
        assert len(indices) == 6, (s, indices)
        return indices

    tags = ["other"] * len(names)

    def mark(start, end, label):
        assert start < end and set(tags[start:end]) == {"other"}, (
            start,
            end,
            label,
            tags[start:end],
        )
        tags[start:end] = [label] * (end - start)

    for i, end in zip(six("flash_fwd_kernel"), find("TokenReduce")[:6], strict=True):
        assert (
            "Gemm" in names[i - 3]
            and "Gemm" in names[i + 2]
            and "Rotary" in names[i - 1]
        )
        mark(i - 4, i - 2, "proj_f")
        mark(i, i + 1, "attention")
        mark(i + 1, i + 3, "proj_f")
        for j in range(i + 4, end + 1):
            n = names[j]
            tags[j] = (
                "expert_f"
                if any(
                    k in n
                    for k in (
                        "MXFP8",
                        "PackedInputGather",
                        "ExpertQuantPortfolio",
                        "MixedPeaks",
                        "DensePack",
                        "PairedSaveGate",
                        "situ_edenFused",
                        "PingPongGemm",
                        "Published",
                        "TokenReduce",
                    )
                )
                else "router_f"
            )
    shared = six("GuardedDualGradient" if nv else "MXFP8OrientedDualQuantKernel")
    routed = six("TokenTilewidth" if nv else "Preparetokens8192_experts32")
    for s, r, end, flash in zip(
        shared,
        routed,
        six("MetadataBackwardKernel"),
        six("flash_bwd_dot_do_o"),
        strict=True,
    ):
        start = min(r, max(j for j in find("ScatterRow") if j < end)) if nv else r - 1
        assert "TokenReduce" in names[end - 1]
        mark(s, start, "shared_b")
        mark(start, end, "routed_b")
        proj = flash - (5 if nv else 3)
        assert "Gemm" in names[flash - 1] and "Gemm" in names[flash + (10 if nv else 8)]
        assert "InputGradient" in names[proj] if nv else "VectorQuad" in names[proj]
        norm = max(j for j in range(end, proj) if "triton_red_fused" in names[j])
        mark(end, norm, "router_b")
        mark(proj, flash, "proj_b")
        mark(flash, flash + 3, "attention")
        assert "Rotary" in names[flash + 3]
        mark(flash + 6, flash + (11 if nv else 9), "proj_b")
    start = names.index("reduce_kernel")
    assert names[start - 1] == "vectorized_elementwise_kernel"
    mark(start, len(names), "optimizer")
    times, gap = interval(call)
    totals = defaultdict(float)
    for name, tag, t in zip(names, tags, times, strict=True):
        if "Rotary" in name:
            assert tag == "other"
            tag = "rotary"
        totals[tag] += t / 1000
    totals["gap"] = gap / 1000
    stats = costs(call, arm)
    assert abs(sum(totals.values()) - stats["graph_us"]) < 1e-3
    if detail:
        assert nv
        parts = (
            "GuardedDualGradient",
            "GradientPeaks",
            "DenseJoint",
            "CorrectedDerivative",
            "TokenTilewidth",
            "ScatterRow",
            "DownPeaks",
            "PartnerTilepartner",
            "Restorepartner",
            "InputGradientpartials",
            "RoundAxesrounding",
        )
        detail_us = defaultdict(float)
        for name, tag, ns in zip(names, tags, times, strict=True):
            for part in parts:
                if part in name:
                    detail_us[tag + "_" + part] += ns / 1000
        assert abs(sum(detail_us.values()) - stats["nv_backward_prep_us"]) < 1e-3
        return dict(sorted(detail_us.items()))
    return {**dict(sorted(totals.items())), **stats}


def results(folder, raw, stem="dyprofile", *, detail=False):
    for board in (0, 1):
        path = stem + str(board)
        run = json.loads((folder / (path + ".json")).read_bytes())
        verify(folder, board, run)
        for arm, _, rows in graphs(raw / (path + ".sqlite"), "expert"):
            if detail and arm.startswith("mx"):
                continue
            assert len(run["history"][arm]) == 24
            calls = defaultdict(list)
            for row in rows:
                calls[row[-1]].append(row)
            assert len(calls) == 12
            for step, call in enumerate(calls.values(), 13):
                yield dict(
                    board=board, arm=arm, step=step, **profile(call, arm, detail=detail)
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("raw", type=Path)
    p.add_argument("--detail", action="store_true")
    a = p.parse_args()
    output = "preparation.csv" if a.detail else "profile.csv"
    write(a.folder / output, list(results(a.folder, a.raw, detail=a.detail)))
