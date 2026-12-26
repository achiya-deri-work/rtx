"""Independent scatter and token pack for BF16 and FP32 E32 gradients."""

import json
from dataclasses import replace

import pytest
import torch
from test_situ_eden import gpu

from benchmarks.compare_situ_experts import sample
from rtx.autotune.situ_experts import _space, tune_situ_experts
from rtx.experimental_situ_moe import _parallel_dy, _scatter_dy, _token_dw

PARALLEL = "64x64x128_parallel"


def test_search_scope():
    options = {
        "expanded_rows": 32768,
        "channels": 512,
        "routes": 4,
        "packed_x_bytes": 32768 * 512 * 9 // 16,
        "weight_bytes": 32 * 512 * 384 * 2,
        "rotation_size": 16,
        "square_weights": True,
        "scatter_eligible": True,
        "down_panels": (0, 256),
    }
    axes, plans = _space(1024, 128, "hidden", **options)
    assert PARALLEL in axes["dy_tile"]
    (choice,) = [p for p in plans[:8] if p.dy_tile == PARALLEL]
    assert replace(choice, dy_tile="64x64x256") in plans[:8]
    assert choice.plan(square_weights=True, rotation_size=16).token_parallel
    with pytest.raises(ValueError, match="scatter_dy"):
        replace(choice, scatter_dy=False).plan(square_weights=True, rotation_size=16)
    for alt in (
        {"routes": 8},
        {"channels": 768},
        {"expanded_rows": 65536},
        {"scatter_eligible": False},
        {"fixed_weight_scale": True},
    ):
        axes, plans = _space(1024, 128, "hidden", **(options | alt))
        assert PARALLEL not in axes.get("dy_tile", ())
        assert all(p.dy_tile != PARALLEL for p in plans)


@gpu
@pytest.mark.parametrize("offset", [0, 1])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_replay(offset, dtype):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), torch.no_grad():
        g = torch.randn(8192 * 512 + offset, dtype=dtype, device="cuda")[offset:].view(
            8192, 512
        )
        inv = torch.arange(32768, device="cuda").reshape(8192, 4)
        index = (inv.flatten() // 4).int()
        signs = torch.rand(128, device="cuda")
        args = (g, inv, index, signs)
        _parallel_dy(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = _parallel_dy(*args)
        for std in (0.0, 1e-26, 1e12, 0.01):
            inv.copy_(torch.randperm(32768, device="cuda").view_as(inv))
            index.copy_(inv.flatten().argsort() // 4)
            signs.uniform_()
            g.normal_(std=std)
            g[::7, ::8] = -0.0
            *ref, copy = _scatter_dy(g.float(), inv, True)
            ref.extend(_token_dw(copy, index, signs, 32, 32, 16, 16, True))
            for v in out:
                v.view(torch.uint8).fill_(165)
            graph.replay()
            for a, b in zip(out, ref, strict=True):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        if not offset:
            torch.library.opcheck(_parallel_dy, args)
            with pytest.raises(ValueError, match="contiguous"):
                _parallel_dy(g, inv, index.long(), signs)
            with pytest.raises(ValueError, match="gradient"):
                _parallel_dy(g.half(), inv, index, signs)


@gpu
def test_search_and_reload(tmp_path):
    (x, gu, w, weights), ids, inv, _ = sample(32, 1024, 4, 512, 128)

    def tune():
        return tune_situ_experts(
            x,
            gu,
            w,
            (ids, weights, inv),
            rotation_size=16,
            square_weights=True,
            route_gradient="hidden",
            output_dir=tmp_path,
            max_trials=8,
            time_budget_s=180,
        )

    before = torch.cuda.get_rng_state()
    first = tune()
    assert torch.equal(before, torch.cuda.get_rng_state())
    rows = [
        json.loads(line)
        for line in (tmp_path / "observations.jsonl").read_text().splitlines()
    ]
    assert first.evaluated_trials == len(rows) == 8
    assert all(r["outcome"]["status"] == "ok" for r in rows)
    configs = [r["config"] for r in rows]
    (candidate,) = [p for p in configs if p["dy_tile"] == PARALLEL]
    assert dict(candidate, dy_tile="64x64x256") in configs
    second = tune()
    assert second.session_id == "cache" and first.config == second.config
    assert torch.equal(before, torch.cuda.get_rng_state())
