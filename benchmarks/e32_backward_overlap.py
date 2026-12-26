"""Test using the original BF16 gradient and overlapping E32 backward work."""

import argparse
import json
import operator
from contextlib import nullcontext
from copy import copy
from pathlib import Path
from unittest.mock import patch

import torch
from torch import Tensor
from torch._inductor.pattern_matcher import stable_topological_sort

from rtx.experimental_dx_inductor import ProjectionScaleRounding
from rtx.experimental_ms_eden import _operand_streams
from rtx.experimental_situ_inductor import _reuse_gradient

from . import e32_route_overlap as ov

dense = ov.dense
moe = ov.routed_ops


@torch.library.custom_op(
    "rtx_study::e32_backward_overlap", mutates_args=(), device_types="cuda"
)
def _products(
    primary: list[Tensor],
    weight: list[Tensor],
    path: str,
    tile: str,
    first: bool,
    k128: bool,
    dy: list[Tensor],
) -> list[Tensor]:
    device = dy[0].device
    caller = torch.cuda.current_stream(device)
    entry = _operand_streams(device, caller)
    if entry is None:
        raise RuntimeError("No side stream for E32 study")
    streams, lock = entry
    side = streams[0]
    with lock:
        side.wait_stream(caller)
        try:
            with torch.cuda.stream(side):
                for t in dy:
                    t.record_stream(side)
                routed = moe._parallel_dy(*dy)
                for t in routed:
                    t.record_stream(caller)
            shared = dense._paired_products(primary, weight, path, tile, first, k128)
        finally:
            caller.wait_stream(side)
    return [*shared, *routed]


@_products.register_fake
def _fake(primary, weight, path, tile, first, k128, dy):
    return [
        *dense._paired_products(primary, weight, path, tile, first, k128),
        *moe._parallel_dy(*dy),
    ]


def rewrite(graph, phase):
    packs = [n for n in graph.nodes if n.target == moe._parallel_dy._opoverload]
    if not packs:
        return 0
    assert len(packs) == 6
    for pack in packs:
        _reuse_gradient(graph, pack)
        if phase == "reuse":
            continue
        mode = "paired_corrected" if phase == "down" else "row_restore"
        pair = next(
            n
            for n in graph.nodes
            if n.target == dense._paired_products._opoverload and n.args[2] == mode
        )
        with graph.inserting_before(pair):
            joined = graph.call_function(
                _products._opoverload, args=(*pair.args, list(pack.args))
            )
        vals = []
        for old in (pair, pack):
            for user in list(old.users):
                assert user.target == operator.getitem and user.args[1] >= 0
                user.args = (joined, len(vals) + user.args[1])
            vals.extend(old.meta["val"])
            graph.erase_node(old)
        joined.meta["val"] = vals
    stable_topological_sort(graph)
    graph.lint()
    return len(packs)


def run(board, reverse, labels):
    job = ov.study.job
    old = job.capture
    original = ProjectionScaleRounding.__call__
    calls = iter(reversed(labels) if bool(board) ^ reverse else labels)
    sites = {}

    def capture(*args):
        key = next(calls)
        if key in ("mx_side_count", "nv_side_count", "mx", "nv"):
            return old(*args)
        phase = key.split("_")[2]
        sites[key] = 0
        if phase == "direct":
            schedule = job.study.E32SiTUBackward(reuse_dy=True)
            with patch.object(job.study, "E32SiTUBackward", return_value=schedule):
                arm = old(*args)
            sites[key] = schedule.reused
            assert schedule.reused == 6, sites
            return arm

        def transform(self, graph):
            original(self, graph)
            if phase == "cast":
                for node in graph.nodes:
                    if node.target == moe._parallel_dy._opoverload:
                        assert node.args[0].meta["val"].dtype == torch.bfloat16
                        sites[key] += 1
                return
            sites[key] += rewrite(graph, phase)

        if phase == "cast":
            cfg = copy(args[0])
            cfg.graph_cast = True
            args = (cfg, *args[1:])
        with patch.object(ProjectionScaleRounding, "__call__", transform):
            arm = old(*args)
        assert sites[key] == 6, sites
        return arm

    with patch.object(job, "capture", capture):
        data = ov.run(board, reverse, labels, [512, 2])
    return dict(data, sites=sites)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("out", type=Path)
    p.add_argument(
        "arms",
        nargs="+",
        choices=(
            "mx",
            "nv",
            "mx_side_count",
            "nv_side_count",
            "nv_side_cast_count",
            "nv_side_direct_count",
            "nv_side_reuse_count",
            "nv_side_down_count",
            "nv_side_gate_count",
        ),
    )
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--trace", action="store_true")
    a = p.parse_args()
    if (
        a.out.exists()
        or len(a.arms) != len(set(a.arms))
        or (a.trace and a.arms != ["mx_side_count", "nv_side_direct_count"])
        or (not a.trace and not {"nv", "nv_side_count"}.issubset(a.arms))
        or (not a.trace and "mx_side_count" in a.arms and "mx" not in a.arms)
    ):
        p.error(
            "Use a fresh output and unique arms with nv, nv_side_count and the matching controls"
        )
    ov.study.job.base.study.setup()
    torch.set_float32_matmul_precision("highest")
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
        patch.object(ov.study.job.base.timing, "interleave", ov.trace)
        if a.trace
        else nullcontext(),
    ):
        data = run(a.board, a.reverse, a.arms)
    with a.out.open("x") as f:
        json.dump(data, f, allow_nan=False)
