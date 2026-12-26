"""BF16-source projection training, saved layouts and private tuning namespace."""

from dataclasses import asdict
from functools import partial

import pytest
import torch

from benchmarks.compare_eden_pack import validate
from benchmarks.compare_situ_mx import capture
from benchmarks.eden_forward_save import grad, project
from rtx.autotune.eden_projection import _direct_plans, tune_direct_projection
from rtx.configs.mxfp8 import MXFP8Problem
from rtx.configs.nvfp4 import NVFP4Problem
from rtx.configs.pingpong import pingpong_config
from rtx.experimental_direct_projection import (
    _direct_axes,
    _direct_pack,
    _direct_products,
    _full_n,
    _gemm,
    direct_projection,
)
from rtx.experimental_eden_projection import _pack_pair

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


def test_full_n_eligibility():
    problem = NVFP4Problem(8192, 1536, 512)
    assert pingpong_config(fp4=True, tile_k=256, swizzle=12).rejection(problem) is None
    for bad in (
        pingpong_config(fp4=True, tile_k=128, swizzle=12),
        pingpong_config(fp4=True, tile_k=256, swizzle=6),
        pingpong_config(fp4=True, tile_k=256, swizzle=12, raster="m"),
    ):
        assert bad.rejection(problem)
    assert pingpong_config(swizzle=12).rejection(MXFP8Problem(8192, 1536, 512))
    for shape in [(512, 512, 1536), (8192, 384, 1536), (32768, 512, 128)]:
        axes, plans = _direct_plans(*shape, 170, None)
        assert "k256_full_n" not in axes["fwd"]
        assert all(p.fwd != "k256_full_n" for p in plans)
    for policy in (None, True, False):
        axes, plans = _direct_plans(32768, 512, 1536, 170, policy)
        for save in axes["prepack"]:
            assert {p.fwd for p in plans[:8] if p.prepack == save} >= {
                "k256_full_n",
                "k256",
                "plain",
            }
        assert "k256_full_n" not in axes["dx"]
    assert any(
        p.fwd == "projection_wide"
        for p in _direct_plans(4096, 512, 512, 170, None)[1][:8]
    )


@pytest.mark.parametrize("n", [768, 2304])
def test_split_schedules(n):
    for save in (None, False, True):
        axes, plans = _direct_plans(65536, 768, n, 170, save)
        assert ("k256_split" in axes["fwd"]) == (save is not True)
        assert any(p.fwd == "k256_split" for p in plans[:8]) == (save is not True)
        assert all(not p.prepack for p in plans if p.fwd == "k256_split")
    assert "k256_split" not in _direct_plans(32768, 768, n, 170, None)[0]["fwd"]
    x = torch.empty((65536, 768), device="meta", dtype=torch.bfloat16)
    w = x[:n]
    with pytest.raises(ValueError, match="Split projection"):
        direct_projection(x, w, fwd="k256_split", prepack=True)
    with pytest.raises(ValueError, match="Split projection"):
        direct_projection(x[:32768], w, fwd="k256_split")


@gpu
@pytest.mark.parametrize("n", [768, 2304])
def test_split_training_replay(n):
    x = torch.randn(65536, 768, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    w = torch.randn(n, 768, dtype=x.dtype, device=x.device).mul_(0.02).requires_grad_()
    dy = torch.randn(65536, n, dtype=x.dtype, device=x.device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        ref, split = [
            capture(
                partial(direct_projection, fwd=tile, parallel="dw_first"), (x, w), dy
            )
            for tile in ("k256_full_n", "k256_split")
        ]
        validate(ref, split, x, w, dy)
        stream.synchronize()


def test_direct_schedule_constraints():
    for saves in (None, False, True):
        for m, d, n in ((128, 384, 256), (4096, 512, 768), (8192, 768, 2304)):
            axes, plans = _direct_plans(m, d, n, 170, saves)
            assert {p.parallel for p in plans} == {"serial", "dw_first", "dx_first"}
            assert len(plans) == len(set(plans))
            assert (
                {p.prepack for p in plans}
                == set(axes["prepack"])
                == ({saves} if saves is not None else {True, False})
            )
            assert all(
                (p.dx == "plain" or n % 256 == 0)
                and (p.fwd == "plain" or d % 256 == 0)
                and (p.dw != "k256" or m % 256 == 0)
                for p in plans
            )
    a = torch.empty(128, 128, device="meta", dtype=torch.bfloat16)
    for kwargs in (
        {"dw": "k256"},
        {"fwd": "projection_wide"},
        {"fwd": "k256_full_n"},
        {"dx": "k256_full_n"},
        {"dx": "k256"},
        {"prepack": 0},
        {"parallel": "bad"},
        {"dw": "64x256"},
    ):
        with pytest.raises(ValueError):
            direct_projection(a, a, **kwargs)


@gpu
@pytest.mark.parametrize("shape", [(128, 128, 128), (512, 256, 384)])
def test_raw_packs(shape):
    m, d, n = shape
    torch.manual_seed(884)

    def unaligned(r, c):
        return (
            torch.empty(r * c + 1, dtype=torch.bfloat16, device="cuda")[1:]
            .view(r, c)
            .normal_()
        )

    x, w, y = unaligned(m, d), unaligned(n, d) * 0.02, unaligned(m, n)
    u = torch.rand(m * n // 8 + 1, device="cuda")[1:]
    if m == 128:
        torch.library.opcheck(_direct_pack, (x, w))
        for saved in ([], [x, w]):
            torch.library.opcheck(_direct_axes, (y, u, saved))
    for scale in (1, 0, 0.001):
        x.normal_(std=scale)
        w.normal_(std=0.02 * scale)
        x[::8, :16] = 0
        x[::15, -1] = 12
        w[::16, 0] = -0.4
        y.normal_(std=scale)

        def fixed(a, b):
            return _pack_pair(a, b, u[:0], True)

        rows = fixed(x, w)
        t = x.T.contiguous()
        v = w.T.contiguous()
        cols = [*fixed(t, t)[:2], *fixed(v, v)[2:4]]
        result = _direct_pack(x, w)
        expected = [*rows[:4], *cols, rows[-1]]

        def equal(a, b):
            for p, q in zip(a, b, strict=True):
                assert torch.equal(p.view(torch.uint8), q.view(torch.uint8))

        equal(result, expected)
        ref = grad(y, u[:128], u[:128], u, False)
        equal(_direct_axes(y, u, []), ref)
        equal(_direct_axes(y, u, [x, w]), [*ref, *cols])


@gpu
def test_full_n_packed():
    x = torch.randn(512, 256, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(384, 256, dtype=x.dtype, device=x.device) * 0.02
    x[::8] = 0
    a, sa, b, sb, *_, f = _direct_pack(x, w)
    args = (a, b, sa, sb, f)
    torch.library.opcheck(
        _full_n,
        args,
        test_utils=(
            "test_faketensor",
            "test_autograd_registration",
            "test_aot_dispatch_dynamic",
        ),
    )
    assert torch.equal(_full_n(*args), direct_projection(x, w))
    with pytest.raises(ValueError):
        _full_n(a, b, sb, sa, f)


@gpu
@pytest.mark.parametrize("fwd", ["projection_wide", "k256_full_n"])
def test_training_graphs_and_partial_gradients(fwd):
    torch.manual_seed(747)
    x = torch.randn(512, 256, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    w = (0.02 * torch.randn(768, 256, dtype=x.dtype, device=x.device)).requires_grad_()
    y = torch.randn(512, 768, dtype=x.dtype, device=x.device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        ref = capture(project, (x, w), y)
        for save in [True, False]:
            op = partial(
                direct_projection,
                prepack=save,
                parallel="dw_first" if save else "dx_first",
                dx="projection_wide",
                fwd=fwd,
                dw="64x64",
            )
            g = capture(op, (x, w), y)
            validate(ref, g, x, w, y)
            previous = g[3][1].clone()
            g[0].replay()
            g[1].replay()
            assert not torch.equal(g[3][1], previous)
            for i in range(2):
                args = (x, w.detach()) if i == 0 else (x.detach(), w)
                torch.manual_seed(713)
                actual = torch.autograd.grad(op(*args), args[i], y)[0]
                torch.manual_seed(713)
                expected = torch.autograd.grad(project(*args), args[i], y)[0]
                assert torch.equal(actual, expected)
        stream.synchronize()


@gpu
def test_direct_tuning_retention_cache(tmp_path):
    x = torch.randn(2, 256, 256, dtype=torch.bfloat16, device="cuda")
    w = 0.02 * torch.randn(384, 256, dtype=x.dtype, device=x.device)
    state = torch.cuda.get_rng_state()
    for policy in (None, True, False):
        tune = partial(
            tune_direct_projection,
            x,
            w,
            prepack=policy,
            output_dir=tmp_path,
            max_trials=4,
        )
        result = tune()
        # Automatic selection measures each policy separately. A forced
        # policy can then reuse its own phase records, even if it lost.
        assert result.evaluated_trials == (4 if policy is None else 0)
        cached = tune()
        assert cached.evaluated_trials == 0 and cached.config == result.config
        if policy is not None:
            assert result.config.prepack is policy
            cold = tune(output_dir=tmp_path / str(policy))
            assert cold.config.prepack is policy and cold.evaluated_trials == 4
        assert torch.equal(
            direct_projection(x, w, **asdict(result.config)), project(x, w)
        )
        assert torch.equal(state, torch.cuda.get_rng_state())


@gpu
def test_products_independent_capture_streams():
    torch.manual_seed(349)
    captures = []
    for i, n in enumerate((384, 768)):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            x, w, y = [
                torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
                for shape in ((512, 256), (n, 256), (512, n))
            ]
            u = torch.rand(y.numel() // 8, device="cuda")
            qx, ax, qw, aw, fx, fw, xt, xa, wt, wa = _direct_axes(y, u, [x, w])
            a, b = [qx, wt, ax, wa, fx], [qw, xt, aw, xa, fw]
            args = a, b, "plain", "64x64", bool(i)
            if not i:
                # Torch 2.15 schema_check_mode uses unsupported FP8 mul_cuda.
                original = [t.view(torch.uint8).clone() for t in a + b]
                torch.library.opcheck(
                    _direct_products,
                    args,
                    test_utils=(
                        "test_faketensor",
                        "test_autograd_registration",
                        "test_aot_dispatch_dynamic",
                    ),
                )
            expected = _gemm(*a, "plain"), _gemm(*b, "64x64")
            warm = _direct_products(*args)
            if not i:
                for value, saved in zip(a + b, original, strict=True):
                    assert torch.equal(value.view(torch.uint8), saved)
                for j, result in enumerate(warm):
                    assert all(
                        result.untyped_storage().data_ptr()
                        != t.untyped_storage().data_ptr()
                        for t in (*a, *b, *warm[:j])
                    )
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                actual = _direct_products(*args)
            captures.append((stream, graph, args, actual, expected))
    for _ in range(5):
        for stream, graph, _, actual, _ in captures:
            with torch.cuda.stream(stream):
                for value in actual:
                    value.fill_(float("nan"))
                graph.replay()
    for stream, _, _, actual, expected in captures:
        stream.synchronize()
        for a, b in zip(actual, expected, strict=True):
            assert torch.equal(a, b)


def test_split_dw_legal_space():
    from rtx.autotune.eden_projection import _matches, _pin_forward

    for n, tile in [(512, "64x128_split4"), (1536, "128x128_split4")]:
        shape = (8192, 512, n, 170, False)
        assert not any("split" in k for k in _direct_plans(*shape)[0]["dw"])
        axes, plans = _direct_plans(*shape, allow_split_k=True)
        _, pinned = _pin_forward(axes, plans, "plain")
        assert any(p.dw == tile and p.parallel == "dw_first" for p in pinned[:4])
    assert not any(
        "split" in k
        for k in _direct_plans(384, 512, 512, 170, True, allow_split_k=True)[0]["dw"]
    )
    assert not any(
        "split" in k
        for k in _direct_plans(8192, 32768, 32768, 170, True, allow_split_k=True)[0][
            "dw"
        ]
    )
    with pytest.raises(ValueError, match="split-K"):
        direct_projection(
            torch.empty(384, 512, dtype=torch.bfloat16),
            torch.empty(512, 512, dtype=torch.bfloat16),
            dw="64x128_split4",
        )
    reference = (torch.ones(4),) * 3
    delta = reference[0] * 1.001
    assert _matches((*reference[:2], delta), reference, True)
    assert not _matches((*reference[:2], delta), reference, False)
    assert not _matches((delta, *reference[1:]), reference, True)
    assert not _matches((*reference[:2], delta * 2), reference, True)


@gpu
@pytest.mark.parametrize("n,tile", [(512, "64x128_split4"), (1536, "128x128_split4")])
def test_split_dw_replay(n, tile, tmp_path):
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(711)

        def sample(*shape):
            return torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * 0.02

        x, w = sample(8192, 512), sample(n, 512)
        dy = sample(8192, n)
        u = torch.rand(dy.numel() // 8, device="cuda")
        qx, ax, qw, aw, fx, fw, xt, xa, wt, wa = _direct_axes(dy, u, [x, w])
        left, right = [qx, wt, ax, wa, fx], [qw, xt, aw, xa, fw]
        ox, ow = _gemm(*left, "plain"), _gemm(*right, tile)
        ref = _gemm(*right, "64x128")
        assert (ow.float() - ref.float()).norm() < 0.005 * ref.float().norm()
        for first in (True, False):
            _direct_products(left, right, "plain", tile, first)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                a, b = _direct_products(left, right, "plain", tile, first)
            for _ in range(3):
                a.fill_(float("nan"))
                b.fill_(float("nan"))
                g.replay()
                assert torch.equal(a, ox) and torch.equal(b, ow)
        kw = {
            "output_dir": tmp_path,
            "prepack": False,
            "fixed_fwd": "plain",
            "max_trials": 6,
            "allow_split_k": True,
        }
        tuned = tune_direct_projection(x, w, **kw)
        cached = tune_direct_projection(x, w, **kw)
        assert tuned.evaluated_trials == 6 and cached.evaluated_trials == 0
        assert tuned.config == cached.config
