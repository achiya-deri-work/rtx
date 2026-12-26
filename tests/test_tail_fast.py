"""Matched schedule coverage and complete update accounting."""

import pytest
import torch

from benchmarks import profile_tail_fast as perf
from benchmarks import tail_fast_layers as layers


@pytest.mark.parametrize("role", ["qkv", "out", "situ"])
def test_plans(role):
    for width in (512, 768, 1024):
        a, b = [layers.plans(k, role, width) for k in ("mx", "nv")]
        assert len(a) == len(b) == len(set(a)) == len(set(b))


def test_full_step_ratios():
    groups = [
        {"mx": [13.0] * 4, "nv": [10.0] * 4, "order": order} for order in perf.ORDERS
    ]
    assert perf.summarize(groups, 8192)["all_pass"]
    groups[-1]["nv"] = [11.0] * 4
    result = perf.summarize(groups, 8192)
    assert not result["all_pass"] and result["speed"] == 1.3
    assert result["nv"]["tps"] == 819200
    with pytest.raises(ValueError, match="Incomplete"):
        perf.summarize(groups[:-1], 8192)


@pytest.mark.parametrize(
    "layout",
    [
        layers.Layout(512, 1280, 1),
        layers.Layout(768, 1536, 1),
        layers.Layout(1024, 2560, 1, 128),
    ],
)
def test_logical_matrices(layout):
    model = layers.backbone(layout, 713, "cpu")
    masters = [p.detach().float().requires_grad_() for p in model.parameters()]
    opt = perf.optimizer(model, masters, layout, "muon")
    assert (
        sum(len(views) for _, views in opt.slices)
        == 3 * layout.width // layout.head + 4
    )
    assert all(p.dtype == torch.float32 for p in masters)
    init = perf.job.digest(model.parameters())
    for mode in ("nv", "mx"):
        for role in ("qkv", "out", "situ"):
            layer = model.layers[0]
            for spec in layers.plans(mode, role, layout.width):
                mod = layers.variant(layer, mode, role, spec, 8192)
                assert all(
                    any(p is q for q in layer.parameters()) for p in mod.parameters()
                )
    assert perf.job.digest(model.parameters()) == init


def test_attention_core_preserves_interleaved_rope_and_gradients():
    from rtx.models.decoder import DecoderConfig, DecoderLayer

    torch.manual_seed(714)
    config = DecoderConfig(
        vocab_size=257,
        num_layers=1,
        hidden_size=256,
        intermediate_size=512,
        num_attention_heads=4,
        post_sublayer_norm=False,
        embedding_scale=False,
        mlp_activation="situ",
    )
    layer = DecoderLayer(config, layer_depth=1, device="cpu")
    x = torch.randn(2, 16, 256, dtype=torch.bfloat16, requires_grad=True)
    block = layers.CommonBlock(layer, layers.normalized, layers.attention_core)
    params = (x, *layer.parameters())
    dy = torch.randn_like(x)
    ref = layer(x)
    expected = torch.autograd.grad(ref, params, dy)
    actual = block(x)
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    for a, b in zip(torch.autograd.grad(actual, params, dy), expected, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_report_accounts_for_reversed_run(monkeypatch):
    from benchmarks import report_tail_fast as report

    # The second device runs NVFP4 first. Ratio direction must not depend on JSON order.
    meta = dict.fromkeys(("peak_mib", "audit_peak_mib", "prepare_s", "setup_s"), 1)
    models = {
        k: {
            **meta,
            "phases": {"median": {"forward": t, "backward": 2 * t}},
            "compiler": {},
        }
        for k, t in [("nv", 2), ("mx", 3)]
    }
    groups = [
        {"mx": [13.0] * 4, "nv": [10.0] * 4, "order": order} for order in perf.ORDERS
    ]
    raw = {
        "models": models,
        "summary": perf.summarize(groups, 8192),
        "setup": {"seed": 714, "batch": 16, "shape": [512], "optimizer": "muon"},
    }
    monkeypatch.setattr(report, "read", lambda path: raw)
    result, _ = report.timings(report.ROOT)
    assert result["fb"] == 1.5 and result["speed"] == 1.3


def test_muon_batched_direction():
    torch.manual_seed(713)
    matrices = torch.randn(4, 64, 128)
    group = torch.optim.Muon([torch.zeros(64, 128)]).param_groups[0]
    matrices[0].zero_()
    torch.testing.assert_close(
        perf.fast.orthogonalize(matrices, group, fast_norm=True),
        perf.job.grouped.orthogonalize(matrices, group),
        atol=0,
        rtol=0,
    )


def test_rounding_draw_placement():
    from benchmarks.profile_tail_fullgraph import BackwardDraws

    rule = BackwardDraws(layers.Layout(), 8192)
    assert rule.expected == ((3146240,), (524544,), (1573120,)) * 16
    assert rule.uuid() != BackwardDraws(layers.Layout(), 16384).uuid()
    graph = torch.fx.Graph()
    other = graph.placeholder("other")
    draws = [
        graph.call_function(torch.ops.aten.rand.default, (shape,))
        for shape in rule.expected
    ]
    graph.output((other, *draws))
    rule(graph)
    assert all(n.meta["partitioner_tag"] == "must_be_in_backward" for n in draws)
    assert not other.meta
    bad = torch.fx.Graph()
    draw = bad.call_function(torch.ops.aten.rand.default, ((41,),))
    with pytest.raises(ValueError, match="Unrecognized"):
        rule(bad)
    assert not draw.meta
