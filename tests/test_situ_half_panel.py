"""Qualification of the H128/H256 64-column expert scratch schedule."""

from dataclasses import replace

import pytest
import torch

from benchmarks.probe_situ_h128_movement import inputs
from rtx.autotune.situ_experts import _serialize, _space
from rtx.experimental_situ_moe import SiTUExpertSchedule, _dx_panels, _panel_project
from rtx.experimental_situ_panel import half_panel

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


@pytest.mark.parametrize(
    "e,c,d,k",
    [
        (128, 1024, 768, 4),
        (64, 2048, 1024, 8),
        (128, 2048, 768, 4),
        (64, 4096, 1024, 8),
    ],
)
def test_half_panel_search(e, c, d, k):
    rows = e * c
    panels = _dx_panels(rows, d, k)
    axes, plans = _space(
        c,
        128,
        "hidden",
        panels=panels,
        down_panels=panels,
        packed_x_bytes=rows * d * 9 // 16,
        weight_bytes=e * d * 384 * 2,
        scatter_eligible=True,
        square_weights=True,
        rotation_size=16,
        expanded_rows=rows,
    )
    enabled = rows >= 262144
    assert ("half_panel" in axes) == enabled
    assert any(p.half_panel for p in plans[:8]) == enabled
    for p in plans:
        assert ("half_panel" in _serialize(p)) == p.half_panel
        assert SiTUExpertSchedule(**_serialize(p)) == p
        if p.half_panel:
            assert p.plan(square_weights=True, rotation_size=16).half_panel
            assert p.down_panel == p.dx_panel == 128
    if enabled:
        candidate = next(p for p in plans[:8] if p.half_panel)
        assert (
            replace(candidate, half_panel=False, wide_down=True, dx_k128=True)
            in plans[:8]
        )


def test_half_panel_plan_guards():
    valid = SiTUExpertSchedule(dx_panel=128, down_panel=128, half_panel=True)
    for kwargs in (
        {"dx_panel": 0},
        {"dx_panel": None},
        {"down_panel": 256},
        {"half_panel": 1},
    ):
        with pytest.raises(ValueError, match="half_panel"):
            replace(valid, **kwargs).plan(square_weights=True, rotation_size=16)
    with pytest.raises(ValueError, match="half_panel"):
        valid.plan()


@gpu
@pytest.mark.parametrize(
    "combine,wide,k128",
    [
        (True, False, False),
        (True, True, False),
        (False, False, True),
        (False, False, False),
    ],
)
@pytest.mark.parametrize("hidden", [128, 256])
def test_split_weight_layout(combine, wide, k128, hidden):
    stream = torch.cuda.Stream()
    with torch.no_grad(), torch.cuda.stream(stream):
        data = inputs([8, 256, 4, 512, hidden], combine)
        args = (*data, 128, k128, combine, wide)
        half_panel(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = half_panel(*args)
        for changed in (False, True):
            if changed:
                # Each half has different codes and scale bytes. Change all
                # four, route weights, factors, and slot ordering on replay.
                for t in data[:2]:
                    t.random_(0, 256)
                for t in data[2:4]:
                    t.copy_(torch.rand(t.shape, device="cuda") + 0.5)
                data[4].uniform_(0.5, 1.5)
                data[6].uniform_(0, 1)
                data[7].copy_(data[7].flip(1))
            graph.replay()
            reference = _panel_project(*data, 128, k128, combine, combine and hidden==128)
            assert reference.isfinite().all() and reference.any()
            assert torch.equal(reference, output)
        with pytest.raises(ValueError, match="128-channel"):
            half_panel(*data, 64, k128, combine, wide)
        with pytest.raises(ValueError):
            half_panel(data[0][:-1], *args[1:])
        stream.synchronize()


@gpu
def test_half_panel_shared_residual():
    from benchmarks.packed_situ_combine import _residual

    data = inputs([8, 256, 4, 512, 256], True)
    routed = half_panel(*data, 128, False, True)
    shared = torch.randn_like(routed, dtype=torch.bfloat16)
    residual = torch.randn_like(shared)
    expected = (residual.float() + (routed + shared.float())).bfloat16()
    actual = _residual(list(data), shared, residual)
    assert torch.equal(actual, expected)
    with pytest.raises(ValueError):
        _residual(list(data), shared[:, :-1], residual)


@pytest.mark.parametrize("producer,other_use,expected", [(True, False, 1), (False, False, 0), (True, True, 0)])
def test_combine_requires_materialized_residual(producer, other_use, expected):
    from torch._subclasses.fake_tensor import FakeTensorMode

    from benchmarks.packed_situ_combine import PackedCombine
    from rtx.optim import _prenorm  # noqa: F401

    graph = torch.fx.Graph()
    with FakeTensorMode():
        bf = torch.empty((51200, 1024), dtype=torch.bfloat16, device="cuda")
        fp = torch.empty((51200, 1024), dtype=torch.float32, device="cuda")
    args = [graph.placeholder(f"p{i}") for i in range(8)]
    residual, shared = graph.placeholder("residual"), graph.placeholder("shared")
    panel = graph.call_function(
        torch.ops.rtx_experimental.situ_half_panel.default, (*args, 128, False, True)
    )
    convert = torch.ops.prims.convert_element_type.default
    wide = graph.call_function(convert, (shared, torch.float32))
    add = graph.call_function(torch.ops.aten.add.Tensor, (panel, wide))
    cast = graph.call_function(convert, (add, torch.bfloat16))
    out = graph.call_function(torch.ops.aten.add.Tensor, (residual, cast))
    for node in (*args, shared, residual, cast, out):
        node.meta["val"] = bf
    for node in (wide, add, panel):
        node.meta["val"] = fp
    result = graph.call_function(torch.ops.rtx.optim_prenorm_pack.default, (out,)) if producer else out
    graph.output((result, panel) if other_use else result)
    rewrite = PackedCombine()
    rewrite(graph)
    graph.lint()
    assert rewrite.count == expected
    if expected:
        assert out.target == torch.ops.rtx_study.packed_half_residual.default
