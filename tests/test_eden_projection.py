"""Projection schedules preserve both gradient orientations and RNG state."""

from dataclasses import asdict

import pytest
import torch

from rtx.autotune.eden_projection import _plans, tune_eden_projection
from rtx.experimental_eden_projection import eden_projection
from rtx.experimental_situ_eden import _dual_gradient, _dual_peaks, _gradient_peaks

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


def test_projection_schedule_constraints():
    for d, tile in [(512, "64x64"), (768, "64x128"), (1024, "64x128")]:
        _, plans = _plans(8192, d, d, 170)
        assert plans[0].dw_tile == tile
        assert all(not p.fused_peaks or p.joint_dy for p in plans)
        assert {p.dw_tile for p in plans} == {"", "64x64", "64x128"}
        assert any(not p.join for p in plans)
        assert all(not p.k128 for p in plans if p.wide_store)
        assert any(p.wide_store for p in plans[:8])
    assert not any(p.wide_store for p in _plans(4096, 384, 768, 170)[1])
    x = torch.empty(128, 128, dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match="K256"):
        eden_projection(x, x, wide_store=True)
    w = torch.empty(128, 256, dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match="K256"):
        eden_projection(w, w, wide_store=True, k128=True)
    with pytest.raises(ValueError, match="tile"):
        eden_projection(x, x, dw_tile="64x256")
    with pytest.raises(ValueError, match="joint_dy"):
        eden_projection(x, x, fused_peaks=True)


@gpu
def test_wide_store_replay_independent_streams():
    # Run a partial final wave on both streams, with independent graph storage.
    from rtx.experimental_eden_projection import _pack_pair
    from rtx.experimental_situ_eden import _product

    torch.manual_seed(171)
    streams = [torch.cuda.Stream() for _ in range(2)]
    records = []
    for stream, (m, d, n) in zip(
        streams, ((16384, 768, 768), (8192, 512, 1536)), strict=True
    ):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            x = torch.randn(m, d, device="cuda", dtype=torch.bfloat16)
            w = torch.randn(n, d, device="cuda", dtype=torch.bfloat16) * 0.02
            q, s, b, t, f = _pack_pair(x, w, x.new_empty(0, dtype=torch.float32), True)
            args = (q, b, s, t, f)
            _product(*args, [], "projection_wide", 16)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                y = _product(*args, [], "projection_wide", 16)[0]
            records.append((stream, graph, args, y))

    for _ in range(8):
        checks = []
        for stream, graph, args, y in records:
            with torch.cuda.stream(stream):
                args[0].random_(256)
                args[1].random_(256)
                y.fill_(float("nan"))
                graph.replay()
                checks.append((y, _product(*args, [], "plain", 16)[0]))
        for stream in streams:
            stream.synchronize()
        for y, expected in checks:
            assert torch.equal(y, expected)


@gpu
def test_dual_peaks_exact():
    torch.manual_seed(14)
    sx, sw = torch.rand(2, 128, device="cuda")
    for m, k in [(128, 128), (384, 768), (4096, 512)]:
        x = torch.empty(m * k + 1, dtype=torch.bfloat16, device="cuda")[1:].view(m, k)
        x.normal_()
        x[3::11] = 0
        x[-1, -3] = 8192
        x[6::9, 7::23] *= 2**-12
        if m == 128:
            torch.library.opcheck(_dual_peaks, (x, sx, sw))
        for a in (x, torch.zeros_like(x)):
            pair = _dual_gradient(a, sx, sw)
            want = (*pair, _gradient_peaks(pair[1], pair[3]))
            got = _dual_peaks(a, sx, sw)
            for t, r in zip(got, want, strict=True):
                assert torch.equal(t, r)


@gpu
@pytest.mark.parametrize("n,tile", [(256, "64x64"), (768, "64x128")])
def test_projection_equivalence(n, tile):
    from benchmarks.compare_situ_backward import capture

    torch.manual_seed(236)
    x = torch.randn(512, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = (
        torch.randn(n, 256, device="cuda", dtype=torch.bfloat16) * 0.02
    ).requires_grad_()
    dy = torch.randn(512, n, device="cuda", dtype=torch.bfloat16)

    def baseline(x, w):
        return eden_projection(x, w, packing="fixed", joint_dy=True, k128=True)

    def changed(x, w):
        return eden_projection(
            x,
            w,
            packing="fixed",
            joint_dy=True,
            k128=True,
            dw_tile=tile,
            join=True,
            fused_peaks=True,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graphs = [capture(op, (x, w), dy) for op in (baseline, changed)]
        for seed in (42, 57):
            with torch.no_grad():
                x.normal_(std=0.6)
                dy.normal_()
            for f, b, _, _ in graphs:
                torch.manual_seed(seed)
                f.replay()
                b.replay()
            for a, b in zip(
                [graphs[0][2], *graphs[0][3]],
                [graphs[1][2], *graphs[1][3]],
                strict=True,
            ):
                assert torch.equal(a, b)
            prev = graphs[1][3][0].clone()
            graphs[1][0].replay()
            graphs[1][1].replay()
            assert not torch.equal(prev, graphs[1][3][0])
        stream.synchronize()
    for which in (0, 1):
        args = (x.detach(), w) if which else (x, w.detach())
        torch.manual_seed(421)
        b = torch.autograd.grad(baseline(*args), args[which], dy)[0]
        torch.manual_seed(421)
        a = torch.autograd.grad(changed(*args), args[which], dy)[0]
        assert torch.equal(a, b)


@gpu
def test_projection_tuner(tmp_path):
    x = torch.randn(
        2, 256, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    w = (
        torch.randn(384, 256, device="cuda", dtype=torch.bfloat16) * 0.02
    ).requires_grad_()
    state = torch.cuda.get_rng_state()

    def tune():
        return tune_eden_projection(
            x, w, packing="fixed", max_trials=5, output_dir=tmp_path
        )

    selection = tune()
    assert selection.evaluated_trials == 5
    cached = tune()
    assert cached.evaluated_trials == 0 and cached.config == selection.config
    assert torch.equal(state, torch.cuda.get_rng_state()) and x.grad is w.grad is None
    actual = eden_projection(x, w, packing="fixed", **asdict(cached.config))
    assert torch.equal(actual, eden_projection(x, w, packing="fixed"))
