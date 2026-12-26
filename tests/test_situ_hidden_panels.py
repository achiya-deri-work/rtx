"""Verify the E128 exact panel schedule and the independent timing audit."""

import pytest
from test_situ_eden import gpu

from benchmarks.report_situ_hidden_panels import BASE, boundaries, load
from benchmarks.screen_situ_hidden_panels import check, inputs
from benchmarks.situ_hidden_panels import geometry, nv, panel


def test_no_split_experts():
    assert geometry(262144, 128, 65536) == (2048, 128, 32)
    assert geometry(131072, 128, 65536) == (1024, 128, 64)
    assert geometry(32768, 1, 16384) == (32768, 512, 1)
    with pytest.raises(ValueError, match="unsplit"):
        geometry(262144, 128, 1024)
    with pytest.raises(ValueError, match="E128"):
        geometry(262144, 64, 65536)


@pytest.mark.parametrize("device", [0, 1])
def test_block_decomposition(device):
    record = load(BASE / "dense_muon/panels" / f"update{device}audit.json")
    for key in ("mx", "publish"):
        result = boundaries(record, key)
        assert result["graph_ms"] < result["block_ms"]
        record["boundaries"][key][3]["gaps_us"][12] += 50
        with pytest.raises(ValueError, match="reconstruct"):
            boundaries(record, key)


@gpu
@pytest.mark.parametrize("tokens", [32768, 65536])
@pytest.mark.parametrize("routed", [False, True])
def test_exact_adjoint(tokens, routed):
    data = inputs(tokens, routed)
    experts = 128 if routed else 1
    mode = "adjoint_paired_stream" if routed else "adjoint_paired_wide"
    plan = (65536, True, False) if routed else (16384, True, tokens == 32768)
    ref = nv._product(*data, mode, 16, False, experts, 16, routed)
    check(panel(*data, experts, *plan), ref, plan)
    check(
        nv._product(*data, "adjoint_paired_panel", 16, False, experts, 16, routed),
        ref,
        plan,
    )


@pytest.mark.parametrize("tokens", (32768, 65536))
def test_panel_search(tokens):
    from dataclasses import replace

    from rtx.autotune.situ_eden import _search_space
    from rtx.autotune.situ_experts import _space
    from rtx.experimental_situ_moe import _dx_panels

    base, axes, update = _search_space(
        tokens, 768, 512, 768, 170, True, rotation_size=16
    )
    assert base.adjoint_path == "paired_panel"
    assert update(base, "bundle", "panel") == base
    for k, values in axes.items():
        for v in values:
            plan = update(base, k, v)
            if plan.adjoint_path == "paired_panel":
                assert plan.joint_dy and plan.pack_scales
    for m, h, k in [(8192, 512, 768), (tokens, 1280, 768), (tokens, 512, 1024)]:
        _, other, _ = _search_space(m, k, h, k, 170, True, rotation_size=16)
        assert "paired_panel" not in other["adjoint_path"]
    rows = tokens * 4
    panels = _dx_panels(rows, 768, 4)
    opts = {
        "panels": panels,
        "down_panels": panels,
        "expanded_rows": rows,
        "channels": 768,
        "packed_x_bytes": rows * 768 * 9 // 16,
        "weight_bytes": 128 * 384 * 768 * 2,
        "scatter_eligible": True,
        "square_weights": True,
        "rotation_size": 16,
    }
    axes, plans = _space(rows // 128, 128, "hidden", **opts)
    assert "paired_panel" in axes["adjoint"]
    pick = next(p for p in plans[:8] if p.adjoint == "paired_panel")
    assert replace(pick, adjoint="paired_stream") in plans[:8]
    assert pick.half_panel == (tokens == 65536)
    assert (
        pick.plan(square_weights=True, rotation_size=16).paired_mode == "paired_panel"
    )
    for variant in (
        {"channels": 1024},
        {"scatter_eligible": False},
        {"fixed_weight_scale": True},
    ):
        other, _ = _space(rows // 128, 128, "hidden", **(opts | variant))
        assert "paired_panel" not in other["adjoint"]


@gpu
@pytest.mark.parametrize("routed", [False, True])
def test_fallback_alignment(routed):
    import torch

    data = inputs(32768, routed)
    e = 128 if routed else 1
    mode = "adjoint_paired_stream" if routed else "adjoint_paired_wide"
    pre = data[-1][1]
    data[-1][1] = pre.new_empty(pre.numel() + 8)[8:].view_as(pre).copy_(pre)
    assert data[-1][1].data_ptr() % 32 == 16
    ref = nv._product(*data, mode, 16, False, e, 16, routed)
    result = nv._product(*data, "adjoint_paired_panel", 16, False, e, 16, routed)
    for actual, expected in zip(result, ref, strict=True):
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("device", (0, 1))
def test_registered_records(device):
    from benchmarks.report_situ_hidden_panels import (
        tuning,
        verify_registered,
        verify_winners,
    )

    path = BASE / "dense_muon/panels"
    r = load(path / f"update{device}registered.json")
    prototype = load(path / f"update{device}.json")
    verify_registered(r, prototype)
    transferred = verify_winners(path, device, r)
    assert transferred["history"] == r["history"]
    for bank in ("routed", "shared"):
        assert tuning(path, r, bank, device)["reload_trials"] == 0
    r["nv"]["adjoint"] = "paired_stream"
    with pytest.raises(ValueError, match="trajectory"):
        verify_registered(r, prototype)
    transferred = verify_winners(path, device, r)
    assert transferred["history"] == r["history"]
