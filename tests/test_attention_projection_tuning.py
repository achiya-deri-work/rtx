"""Projection scheduling for fixed-precision public attention."""

import json
from dataclasses import replace

import pytest
import torch

import rtx
from rtx._attention_projection import (
    PANEL_STRIDE,
    _configs,
    _projection_options,
    valid_schedule,
)
from rtx.autotune.attention_projection import _finalists, _operands, _proposals
from rtx.self_attention import _valid_plan
from tests.test_mxfp8_self_attention import _case, _check, cuda


def test_projection_schedules_and_precision():
    shape = (2048, 1536, 512)
    ids = _proposals({shape}, True)
    assert {1, 16, 128, 5, 6, 1024}.issubset(ids)
    assert _proposals({shape}, False) == [n for n in ids if n < 16]
    assert all(valid_schedule(i, True) for i in ids)
    assert len({_projection_options(*shape, i) for i in ids}) == len(ids)
    seed, seed_bwd = _configs(0)
    for code in ids:
        f, b = _configs(code)
        assert (f.quant.quant_math, f.quant.quant_amax, f.quant.scale_rounding) == (
            "fp32",
            "fp32",
            "infinity",
        )
        assert (
            b.dx.quant_a == seed_bwd.dx.quant_a and b.dw.quant_a == seed_bwd.dw.quant_a
        )
        assert (b.dx.reduction, b.dw.reduction) == ("full_fp32", "full_fp32")
        if code < 16:
            assert f != seed and b == seed_bwd
        elif code < 128:
            assert b.dx != seed_bwd.dx and b.dw == seed_bwd.dw
        elif code < 1024:
            assert b.dx == seed_bwd.dx and b.dw != seed_bwd.dw
    assert _projection_options(2047, 1536, 512, 1) == (None, None)


def test_packed_plan_validation():
    cfg = rtx.MXFP8AttentionConfig(projection_precision="mxfp8")
    for code in (-1, 9, 80, 640, 2048):
        assert not _valid_plan(27 + PANEL_STRIDE * code, (0, 27), cfg, (True,))
    index = 27 + PANEL_STRIDE * (128 + 32 + 1)
    assert _valid_plan(index, (0, 27), cfg, (True,))
    assert not _valid_plan(index, (0,), cfg, (True,))
    assert not _valid_plan(index, (0, 27), cfg, (False,))
    assert not _valid_plan(
        index, (0, 27), replace(cfg, projection_precision="bf16"), (True,)
    )


def test_composition_preserves_axes():
    def row(a):
        return [{"timing": {"median_us": {"A": a, "B": 1}, "block_speedups": [a] * 4}}]

    assert _finalists(
        {1: row(1.05), 2: row(1.04), 16: row(1.03), 128: row(1.01), 1024: row(0.99)}, 2
    ) == [145, 1]
    assert _finalists({1: row(0.99)}, 1) == []


def test_cross_shapes_and_partial_grad():
    t = (
        torch.empty(256, 512),
        torch.empty(512, 512),
        torch.empty(128, 768),
        torch.empty(128, 768),
        *([None] * 5),
        torch.empty(512, 768),
    )
    pairs = _operands(t, [i in (0, 3) for i in range(len(t))], True)
    assert [(a.shape, b.shape) for a, b in pairs] == [
        ((256, 512), (512, 512)),
        ((512, 768), (256, 768)),
    ]
    assert [(a.requires_grad, b.requires_grad) for a, b in pairs] == [
        (True, False),
        (False, True),
    ]


@cuda
def test_qkv_tuning_warm_cache_and_compile(tmp_path, monkeypatch):
    from rtx.autotune import self_attention as tuner

    opts = {
        "autotune_cache_dir": tmp_path,
        "tuning_policy": rtx.AutotunePolicy.preset("quick", calls_per_sample=1),
    }
    m, x, kw = _case(autotune="balanced", **opts)
    cfg = rtx.MXFP8AttentionConfig(projection_precision="mxfp8", output_storage="mxfp8")
    m.config = cfg
    m.autotune_(x, **kw)
    plan = m.plan_for(x, **kw)
    doc = json.loads(next(tmp_path.rglob("*.json")).read_text())
    assert doc["metadata"]["projection_screen"]
    assert doc["config"]["plan"] == plan.index
    assert x.grad is None and all(p.grad is None for p in m.parameters())
    monkeypatch.setattr(
        tuner, "_measure", lambda *args: pytest.fail("unexpected search")
    )
    cached, _, _ = _case(autotune="cache", **opts)
    cached.config = cfg
    cached.autotune_(x, **kw)
    assert cached.plan_for(x, **kw) == plan
    # Guarantee a nonzero schedule runs through Dynamo even if the seed won.
    base = plan._replace(index=27)
    candidate = base._replace(index=27 + PANEL_STRIDE * (1 + 16 + 128))
    dy = torch.randn_like(x)
    leaves = (x, *m.parameters())
    compiled = torch.compile(
        m, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )
    for _ in range(2):
        y = compiled(x, plan=candidate, **kw)
        ref = m(x, plan=base, **kw)
        _check(
            (y, *torch.autograd.grad(y, leaves, dy)),
            (ref, *torch.autograd.grad(ref, leaves, dy)),
            0.005,
        )
        x.detach().normal_()


def test_split_projection_uses_explicit_budget():
    weights = [torch.empty(512, 512, device="meta") for _ in range(3)]
    budget = 2 * 4 * 3 * 512**2
    shape = (2048, 1536, 512)
    cfg = rtx.MXFP8AttentionConfig(
        projection_precision="mxfp8", max_extra_scratch_bytes=budget
    )
    idx = 27 + PANEL_STRIDE * 640
    assert _valid_plan(idx, (0, 27), cfg, (True,), weights)
    assert not _valid_plan(
        idx, (0, 27), replace(cfg, max_extra_scratch_bytes=budget - 1), (True,), weights
    )
    assert not _valid_plan(33 + PANEL_STRIDE * 640, (0, 33), cfg, (True,), weights)
    ids = _proposals({shape}, True, 27, weights, budget)
    assert 640 in ids and 768 not in ids
    assert _projection_options(256, 1536, 512, 640) == (None, None)


@cuda
@pytest.mark.parametrize("code", (640, 768, 896))
def test_split_gradients(code):
    from rtx._attention_projection import project

    x = torch.randn(4096, 512, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    w = torch.randn(1536, 512, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    dy = torch.randn(4096, 1536, dtype=torch.bfloat16, device="cuda")

    def step(index):
        y = project(x, w, "mxfp8", index)
        return y, *torch.autograd.grad(y, (x, w), dy)

    _check(step(code), step(0), 0.005)


@cuda
def test_projection_all_legal_coordinates():
    from rtx.autotune.attention_projection import _probe

    x = torch.randn(2048, 512, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    w = torch.randn(1536, 512, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    run = _probe([(x, w)])
    ref = run(0)
    for code in _proposals({(2048, 1536, 512)}, True):
        _check(run(code), ref, 0.005)
    assert x.grad is None and w.grad is None


def test_split_and_output_share_the_budget():
    weights = [torch.empty(512, 512, device="meta") for _ in range(3)]
    total = 4 * 2 * 3 * 512**2 + 2 * 2048 * 512
    config = rtx.MXFP8AttentionConfig(
        projection_precision="mxfp8",
        output_storage="mxfp8",
        max_extra_scratch_bytes=total,
    )
    idx = 33 + PANEL_STRIDE * 640
    assert _valid_plan(idx, (0, 33), config, (True,), weights, 2048)
    assert not _valid_plan(
        idx,
        (0, 33),
        replace(config, max_extra_scratch_bytes=total - 1),
        (True,),
        weights,
        2048,
    )
