"""Independent square-4/6 and paired MS-EDEN SiTU checks."""

import pytest
import torch

from benchmarks.compare_nvfp4_packed_gemm import decode
from benchmarks.reference_ms_eden import finalize_scales, fp4_rne, prepare_extended
from rtx._nvfp4_mlp_reference import situ
from rtx.experimental_ms_eden_mlp import DEFAULT
from rtx.experimental_situ_eden import _pack, _partner, _prepare, situ_eden

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


def quant46(t, f, square):
    a = t.reshape(t.shape[0], -1, 16)
    if square:
        a = a.reshape(-1, 16, a.shape[1], 16).transpose(1, 2).flatten(-2)
    peak = a.abs().amax(-1, keepdim=True)

    def fit(grid):
        scale = (peak / (grid * f)).clamp(2**-6, 448).to(
            torch.float8_e4m3fn
        ).float() * f
        val = fp4_rne(a * scale.reciprocal()) * scale
        return val, (a - val).square().sum(-1, keepdim=True)

    x, ex = fit(6)
    y, ey = fit(4)
    out = torch.where(ey < ex, y, x)
    if square:
        out = out.unflatten(-1, (16, 16)).transpose(1, 2)
    return out.reshape_as(t)


def rotate(t, signs, size=128):
    a = t.contiguous().view(-1, 128) * signs
    for i in range(size.bit_length() - 1):
        b, c = a.reshape(-1, 2, 1 << i).unbind(1)
        a = torch.stack((b + c, b - c), 1).reshape(-1, 128)
    return a.reshape_as(t) * size**-0.5


def test_contract():
    def bf(*dims):
        return torch.empty(dims, dtype=torch.bfloat16, device="meta")

    args = bf(2, 64, 256), bf(512, 256), bf(384, 256)
    assert situ_eden(*args).shape == (2, 64, 384)
    with pytest.raises(ValueError, match="divisible"):
        situ_eden(bf(127, 256), *args[1:])
    with pytest.raises(ValueError, match="alpha"):
        situ_eden(*args, alpha=2)


def test_reciprocal_cancellation():
    torch.manual_seed(14)
    x, w, g = torch.randn(13, 7), torch.randn(19, 7), torch.randn(13, 19)
    r = x.abs().amax(1, keepdim=True).sqrt()
    torch.testing.assert_close((x / r @ w.T) * r, x @ w.T)
    torch.testing.assert_close((g * r).T @ (x / r), g.T @ x)
    torch.testing.assert_close(((g * r) @ w) / r, g @ w)


def data(m=256, k=256, h=384, o=128):
    torch.manual_seed(713)

    def rand(a, b, std):
        return torch.randn(a, b, device="cuda").mul_(std).bfloat16()

    x = rand(m, k, 1)
    x[:16, :16] = 0
    x[17::32] *= 8
    return [
        a.requires_grad_() for a in (x, rand(2 * h, k, 0.02), rand(o, h, 0.02))
    ], rand(m, o, 0.01)


@gpu
def test_codecs():
    x = data()[0][0].detach()
    r = x.abs().amax(1).float().sqrt()
    packed = _pack(x, r)
    decoded = decode(*packed)
    ref = quant46(x.float() / r[:, None], packed[2], True)
    torch.testing.assert_close(decoded, ref)
    signs = (2 * torch.randint(0, 2, (128,), device=x.device) - 1).float()
    partner = _partner(packed, signs, packed[0])
    rot = rotate(decoded.T, signs)
    torch.testing.assert_close(decode(*partner), quant46(rot, partner[2], False))
    for mode, source in [("dx", x), ("dw", x.T)]:
        q, tmp = _prepare(x, [signs], mode)
        ref = prepare_extended(rotate(source.float(), signs))
        actual = decode(q, torch.ones_like(tmp), 1)
        torch.testing.assert_close(actual, ref.values.reshape_as(source))
        torch.testing.assert_close(tmp, ref.corrected_scales)


def reference(x, gu, w, dy, alpha, square, batched=False, rotation_size=128):
    if batched:
        n = dy.numel() // 16
        p = x.shape[0] * gu.shape[0] // 16
        draw = torch.rand(512 + 2 * n + 2 * p, device=x.device, dtype=torch.float32)
        flips = iter((2 * (draw[:512].reshape(4, 128) >= 0.5).float() - 1).unbind())
        rounding = iter(draw[512:].split([n, n, p, p]))

    def pack(t):
        f = t.abs().amax().clamp_min(1e-20) / 1536
        return quant46(t, f, square), f

    def signs():
        if batched:
            return next(flips)
        return (2 * torch.randint(0, 2, (128,), device=x.device) - 1).float()

    def mm(g, partner, s):
        b = prepare_extended(rotate(g, s, rotation_size))
        codes, outer = finalize_scales(
            b.corrected_scales,
            next(rounding).view_as(b.corrected_scales)
            if batched
            else torch.rand_like(b.corrected_scales, dtype=torch.float32),
        )
        a = (b.values * codes.float().unsqueeze(-1) * outer).reshape_as(g)
        v, f = partner
        return a @ quant46(rotate(v.T, s, rotation_size), f * 32, False).T

    r = x.abs().amax(1, keepdim=True).float().clamp(2**-12, 2**12).pow(alpha)
    a, b, d = pack(x.float() / r), pack(gu.float()), pack(w.float())
    pre = (a[0] @ b[0].T) * r
    z = situ(*pre.chunk(2, 1), DEFAULT)[0]
    z = quant46(z, 1 / 16, square)
    y = z @ d[0].T
    dd = mm(dy.T.float(), (z, 1 / 16), signs())
    sx, sgx, sgw = signs(), signs(), signs()
    dh = mm(dy.float(), d, sx)
    _, dg, du = situ(*pre.bfloat16().float().chunk(2, 1), DEFAULT)
    dp = torch.cat((dh * dg * r, dh * du * r), 1)
    return y, mm(dp, b, sgx) / r, mm(dp.T, a, sgw), dd


@gpu
@pytest.mark.parametrize("alpha,warps", [(0.0, 4), (0.5, 8), (1.0, 16)])
@pytest.mark.parametrize("square", [True, False])
def test_gradient_oracle(alpha, warps, square):
    args, dy = data()
    state = torch.cuda.get_rng_state()
    y = situ_eden(*args, alpha=alpha, warps=warps, square=square)
    actual = (y, *torch.autograd.grad(y, args, dy))
    torch.cuda.set_rng_state(state)
    with torch.no_grad():
        ref = reference(*args, dy, alpha, square)
        for got, want in zip(actual, ref, strict=True):
            err = (got.float() - want).norm() / want.norm()
            assert err < 0.025, err


@gpu
def test_compile_replay():
    from benchmarks.compare_situ_backward import capture

    args, dy = data()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        ref = torch.autograd.grad(situ_eden(*args), args, dy)
        f, b, y, g = capture(situ_eden, args, dy)
        f.replay()
        b.replay()
        saved = [v.clone() for v in (y, *g)]
        f.replay()
        b.replay()
        assert torch.equal(saved[0], y)
        for actual in (g, saved[1:]):
            for a, b0 in zip(actual, ref, strict=True):
                assert (
                    torch.nn.functional.cosine_similarity(
                        a.float().flatten(), b0.float().flatten(), 0
                    )
                    > 0.90
                )
        assert all(
            torch.isfinite(v).all() and not torch.equal(v, old)
            for v, old in zip(g, saved[1:], strict=True)
        )
        with torch.no_grad():
            args[0].zero_()
        f.replay()
        b.replay()
        assert all(torch.count_nonzero(v) == 0 for v in (y, *g))


@gpu
@pytest.mark.parametrize("index", [0, 1, 2])
def test_partial_gradient_and_outstanding_forwards(index):
    args, dy = data()
    args = [t.requires_grad_(i == index) for i, t in enumerate(args)]
    x, gu, w = args
    fn = torch.compile(situ_eden, fullgraph=True, backend="aot_eager")
    a = fn(x.view(2, 128, -1), gu, w)
    b = fn(x * 0, gu, w)
    zero = torch.autograd.grad(b, args[index], dy.view_as(b))[0]
    assert torch.count_nonzero(zero) == 0
    actual = torch.autograd.grad(a, args[index], dy.view_as(a))[0]
    eager = torch.autograd.grad(situ_eden(*args), args[index], dy)[0]
    assert (
        torch.nn.functional.cosine_similarity(
            actual.float().flatten(), eager.float().flatten(), 0
        )
        > 0.9
    )


@gpu
def test_bad_pair_rejected():
    x = data()[0][0].detach()
    packed = _pack(x, torch.ones(x.shape[0], device=x.device))
    with pytest.raises(ValueError, match="reduction axis"):
        _partner(packed, torch.ones(128, device=x.device), packed[0][:, :32])


@gpu
@pytest.mark.parametrize("linear", [False, True])
def test_delayed_snapshot_and_graph(linear):
    from benchmarks.compare_situ_backward import capture
    from rtx.experimental_situ_eden import DelayedSiTU, SiTUSchedule

    args, dy = data()
    x, gu, w = args
    plan = SiTUSchedule(xor_exchange=True, linear_pack=linear)
    delayed = DelayedSiTU(*args, schedule=plan)
    initial = delayed.history.clone()
    y = delayed(*args)
    assert torch.equal(y, situ_eden(*args, schedule=plan))
    delayed(x * 4, gu * 2, w * 3)
    torch.testing.assert_close(delayed.history[:2], initial[:2] * 2)
    saved = delayed.history.clone()
    delayed.eval()
    delayed(*args)
    torch.testing.assert_close(delayed.history, saved)
    delayed.train()
    state = torch.cuda.get_rng_state()
    first = torch.autograd.grad(y, args, dy)
    torch.cuda.set_rng_state(state)
    ref = torch.autograd.grad(situ_eden(*args, schedule=plan), args, dy)
    for got, want in zip(first, ref, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        args = [t.detach().requires_grad_() for t in args]
        f, b, out, grads = capture(delayed, args, dy)
        f.replay()
        b.replay()
        assert torch.equal(out, situ_eden(*args, schedule=plan))
        for grad, expected in zip(grads, ref, strict=True):
            assert (
                torch.nn.functional.cosine_similarity(
                    grad.float().flatten(), expected.float().flatten(), 0
                )
                > 0.9
            )
        with torch.no_grad():
            x.mul_(4)
        f.replay()
        b.replay()
        torch.testing.assert_close(delayed.history[0], initial[0] * 2)
        assert all(torch.isfinite(t).all() for t in (out, *grads))


@gpu
@pytest.mark.parametrize("batch,size", [(False, 128), (True, 128), (True, 16)])
def test_tune_resume(tmp_path, monkeypatch, batch, size):
    from rtx.autotune import situ_eden as tuning

    args, _ = data()
    before = [a.detach().clone() for a in args]
    rng = torch.cuda.get_rng_state()
    first = tuning.tune_situ_eden(
        *args, output_dir=tmp_path, max_trials=2, batch_draws=batch, rotation_size=size
    )
    assert first.evaluated_trials == 2

    def unexpected(*args, **kwargs):
        pytest.fail("Cache hit compiled an SiTU graph")

    monkeypatch.setattr(tuning, "situ_eden", unexpected)
    again = tuning.tune_situ_eden(
        *args, output_dir=tmp_path, max_trials=2, batch_draws=batch, rotation_size=size
    )
    assert again.evaluated_trials == 0 and first.config == again.config
    assert torch.equal(rng, torch.cuda.get_rng_state())
    for a, old in zip(args, before, strict=True):
        assert torch.equal(a, old) and a.grad is None


@gpu
def test_alternative_scale_launch_is_exact():
    from rtx.experimental_situ_eden import SiTUSchedule

    args, dy = data()
    state = torch.cuda.get_rng_state()
    baseline = torch.autograd.grad(situ_eden(*args), args, dy)
    torch.cuda.set_rng_state(state)
    plan = SiTUSchedule(wide_round=True, xor_exchange=True)
    actual = torch.autograd.grad(situ_eden(*args, schedule=plan), args, dy)
    for got, want in zip(actual, baseline, strict=True):
        assert torch.equal(got, want)


@gpu
def test_delayed_zero_hold_and_resume():
    from rtx.experimental_situ_eden import DelayedSiTU

    args, _ = data()
    layer = DelayedSiTU(*args)
    previous = layer.history.clone()
    zeros = [torch.zeros_like(t) for t in args]
    assert layer(*zeros).count_nonzero() == 0
    assert torch.equal(layer.history, previous)
    other = DelayedSiTU(*zeros)
    other.load_state_dict(layer.state_dict())
    assert torch.equal(layer(*args), other(*args))


@gpu
def test_joint_exact():
    from rtx.experimental_situ_eden import SiTUSchedule

    args, dy = data()
    state = torch.cuda.get_rng_state()
    baseline = torch.autograd.grad(situ_eden(*args), args, dy)
    torch.cuda.set_rng_state(state)
    plan = SiTUSchedule(joint_round=True)
    actual = torch.autograd.grad(situ_eden(*args, schedule=plan), args, dy)
    for got, want in zip(actual, baseline, strict=True):
        assert torch.equal(got, want)


@gpu
@pytest.mark.parametrize(
    ("cols", "path"),
    [
        (8, "fused"),
        (32, "fused"),
        (8, "strips"),
        (8, "wide"),
        (8, "wide_bank"),
        (8, "wide_refine"),
        (8, "wide_max"),
    ],
)
def test_joint_batched_replay_and_unaligned(cols, path):
    from benchmarks.compare_situ_backward import capture
    from rtx.experimental_situ_eden import SiTUSchedule

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        args, dy = data()
        plan = SiTUSchedule(
            joint_round=True,
            batch_draws=True,
            xor_exchange=True,
            adjoint_path=path,
            gate_stripe=path == "wide_refine",
            gu_dw_tile="64x128" if path == "wide_refine" else "",
            down_dw_tile="64x64" if path == "wide_refine" else "",
            z_tile="16x16" if path == "wide_bank" else "",
            dy_tile="32x16" if path == "wide_bank" else "",
            gu_tile="8x8" if path == "wide_bank" else "",
            pack_scales=path == "wide_bank",
            dw_k128=path == "wide_bank",
            dx_k128=path == "wide_bank",
            transpose_cols=cols,
            dy_cols=cols,
        )

        def fn(*args):
            return situ_eden(*args, schedule=plan)

        unaligned = dy.new_empty(dy.numel() + 1)[1:].view_as(dy)
        unaligned.copy_(dy)
        state = torch.cuda.get_rng_state()
        ref = torch.autograd.grad(fn(*args), args, dy)
        torch.cuda.set_rng_state(state)
        check = torch.autograd.grad(fn(*args), args, unaligned)
        assert all(torch.equal(a, b) for a, b in zip(ref, check, strict=True))
        f, b, y, grads = capture(fn, args, dy)
        for _ in range(2):
            f.replay()
            b.replay()
            assert torch.equal(y, situ_eden(*args))
            for g, want in zip(grads, ref, strict=True):
                assert (
                    torch.nn.functional.cosine_similarity(
                        g.float().flatten(), want.float().flatten(), 0
                    )
                    > 0.9
                )
                assert 0.9 < g.float().norm() / want.float().norm() < 1.1
            assert all(not torch.equal(g, t) for g, t in zip(grads, ref, strict=True))
            ref = tuple(g.clone() for g in grads)


@gpu
@pytest.mark.parametrize("restore", [True, False])
def test_batched_oracle(restore):
    from rtx.experimental_situ_eden import SiTUSchedule

    args, dy = data()
    state = torch.cuda.get_rng_state()
    plan = SiTUSchedule(
        joint_round=True,
        batch_draws=True,
        row_restore=restore,
        xor_exchange=True,
        dy_cols=32,
    )
    y = situ_eden(*args, schedule=plan)
    actual = (y, *torch.autograd.grad(y, args, dy))
    torch.cuda.set_rng_state(state)
    with torch.no_grad():
        expected = reference(*args, dy, 0.5, False, batched=True)
    for a, b in zip(actual, expected, strict=True):
        assert (a.float() - b).norm() / b.norm() < 0.025


def test_adjoint_schedule_contract():
    from rtx.experimental_situ_eden import SiTUSchedule

    with pytest.raises(ValueError, match="adjoint"):
        SiTUSchedule(adjoint_path="unknown")
    with pytest.raises(ValueError, match="joint"):
        SiTUSchedule(adjoint_path="wide_max")


@gpu
@pytest.mark.parametrize(
    "path", ["strips", "strips_wide", "wide", "wide_bank", "wide_refine", "wide_max"]
)
@pytest.mark.parametrize("joint", [True, False])
def test_adjoint_matched_draws(path, joint):
    from dataclasses import replace

    from rtx.experimental_situ_eden import SiTUSchedule

    args, dy = data(m=384, h=384, o=128)
    plan = SiTUSchedule(
        joint_round=joint or path == "wide_max",
        batch_draws=joint,
        keep_derivative=joint,
        xor_exchange=joint,
        adjoint_warps=16 if joint else 8,
    )
    for idx in (None, 0, 1):
        xs = [
            a.detach().requires_grad_(idx is None or idx == i)
            for i, a in enumerate(args)
        ]

        def run(schedule, xs=xs):
            y = situ_eden(*xs, schedule=schedule)
            return torch.autograd.grad(y, [a for a in xs if a.requires_grad], dy)

        state = torch.cuda.get_rng_state()
        ref = run(plan)
        expected_rng = torch.cuda.get_rng_state()
        torch.cuda.set_rng_state(state)
        result = run(replace(plan, adjoint_path=path))
        assert torch.equal(expected_rng, torch.cuda.get_rng_state())
        for actual, want in zip(result, ref, strict=True):
            assert torch.equal(actual, want)
    dy.zero_()
    grads = torch.autograd.grad(
        situ_eden(*args, schedule=replace(plan, adjoint_path=path)), args, dy
    )
    assert all(torch.count_nonzero(t) == 0 for t in grads)


def test_operand_search_space():
    from rtx.autotune.situ_eden import _search_space
    from rtx.experimental_situ_eden import SiTUSchedule

    small, axes, update = _search_space(2048, 768, 256, 768, 170, False)
    assert small.adjoint_path == "strips" and small.z_tile != small.down_tile
    assert update(small, "gu_tile", "8x8").x_tile == small.x_tile
    assert update(small, "bundle", "previous").z_tile == "8x4"
    for key, values in axes.items():
        for value in values:
            update(small, key, value)
    large, axes, update = _search_space(8192, 768, 1536, 768, 170, True)
    assert "strips" not in axes["adjoint_path"]
    assert large.x_tile != large.down_tile
    assert not update(
        update(large, "pack_scales", True), "joint_round", False
    ).pack_scales
    with pytest.raises(ValueError, match="tile"):
        SiTUSchedule(down_tile="8x16")
    with pytest.raises(ValueError, match="joint"):
        SiTUSchedule(pack_scales=True)


@gpu
@pytest.mark.parametrize("mode", ["partner_dw", "partner_down"])
def test_joint_packed_scale_bins(mode):
    from rtx.experimental_situ_eden import _join

    src = data(m=128, k=128)[0][0].detach()
    packed = _pack(
        src,
        src.new_ones(128, dtype=torch.float32),
        "input_row" if mode == "partner_dw" else "down_row",
    )
    signs = torch.rand(128, device="cuda")
    # Include every nonnegative E4M3 code, exact midpoints and nearby BF16s.
    levels = (
        torch.arange(127, device="cuda", dtype=torch.uint8)
        .view(torch.float8_e4m3fn)
        .float()
    )
    mid = (levels[:-1] + levels[1:]) / 2
    vals = torch.cat([levels, mid, mid * 0.9921875, mid * 1.0078125])
    tmp = vals.repeat(3)[:1024].bfloat16().view(128, 8)
    peak = tmp.amax().float().view(1)
    for u in (0.0, 0.49999, 0.5, 0.99999):
        draws = torch.full_like(tmp, u, dtype=torch.float32)
        args = (*packed, signs, tmp, peak, draws, mode)
        ref = _join(*args, 8)
        for cols, vpl in ((8, 8), (16, 16), (32, 16)):
            got = _join(*args, cols, vpl, True)
            assert all(
                torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                for a, b in zip(got, ref, strict=True)
            )


@gpu
@pytest.mark.parametrize("joint", [False, True])
def test_specialized_preparation(joint):
    from rtx.experimental_situ_eden import SiTUSchedule

    args, dy = data(m=512, k=256, h=384, o=128)
    mixed = SiTUSchedule(
        adjoint_path="wide_bank",
        joint_round=joint,
        pack_scales=joint,
        dw_k128=True,
        dx_k128=True,
        batch_draws=joint,
        z_tile="16x16",
        down_tile="8x8",
        gu_tile="16x8",
        x_tile="32x16",
        dy_tile="32x16",
    )
    baseline = SiTUSchedule(batch_draws=joint)
    state = torch.cuda.get_rng_state()
    ref = torch.autograd.grad(situ_eden(*args, schedule=baseline), args, dy)
    torch.cuda.set_rng_state(state)
    got = torch.autograd.grad(situ_eden(*args, schedule=mixed), args, dy)
    assert all(torch.equal(a, b) for a, b in zip(got, ref, strict=True))


@gpu
@pytest.mark.parametrize("tile", ["64x64", "64x128"])
def test_small_dw_persistent_halves(tile):
    """All scale halves, non-power-of-two K tiles, multiple persistent waves."""
    from rtx.experimental_situ_eden import _product

    torch.manual_seed(2601)
    m, n, k = 2560, 1280, 384

    def operands(rows):
        q = torch.randint(0, 256, (rows, k // 2), device="cuda", dtype=torch.uint8)
        s = torch.rand(rows, k // 16, device="cuda").to(torch.float8_e4m3fn)
        return q, s

    a, sa = operands(m)
    b, sb = operands(n)
    f = torch.tensor([0.03125, 0.033], device="cuda")
    for _ in range(2):
        (ref,) = _product(a, b, sa, sb, f, [], "plain", 16, True)
        (got,) = _product(a, b, sa, sb, f, [], tile, 16)
        assert torch.equal(got, ref)
        a.bitwise_xor_(37)
        sb.copy_(torch.rand(sb.shape, device="cuda"))


@gpu
@pytest.mark.parametrize("warps", [4, 8, 16])
def test_striped_gate_payload_and_refinement(warps):
    from rtx.experimental_situ_eden import SiTUSchedule, _equalizer, _mm

    args, dy = data(m=384, k=256, h=256, o=384)
    x, gu, _ = args
    r = _equalizer(x, 0.5)
    a = _pack(x, r, "input_row")
    b = _pack(gu, r.new_ones(gu.shape[0]), "input_row")
    left = _mm(a, b, warps, "gate_row", r)
    for mode in ("gate_stripe_row", "gate_staged_row"):
        right = _mm(a, b, warps, mode, r)
        for lbuf, rbuf in zip(left, right, strict=True):
            assert torch.equal(lbuf.view(torch.uint8), rbuf.view(torch.uint8))
    z = (*right[1:], r.new_full((1,), 1 / 16))
    w = _pack(args[2], r.new_ones(args[2].shape[0]), "down_row")
    assert torch.equal(_mm(z, w, warps)[0], _mm(z, w, warps, k128=True)[0])
    plan = SiTUSchedule(
        gate_warps=warps,
        adjoint_warps=warps,
        adjoint_path="wide_refine",
        gate_stripe=True,
        gate_staged=True,
        linear_pack=True,
        down_k128=True,
        gu_dw_tile="64x128",
        down_dw_tile="64x64",
        batch_draws=True,
        joint_round=True,
    )
    from dataclasses import replace

    base = replace(
        plan,
        gate_stripe=False,
        gate_staged=False,
        linear_pack=False,
        down_k128=False,
        adjoint_path="wide_bank",
        gu_dw_tile="",
        down_dw_tile="",
    )
    for scale in (1.0, 2.0**-85, 2.0**40, 0.0):
        state = torch.cuda.get_rng_state()
        expected = torch.autograd.grad(
            situ_eden(*args, schedule=base), args, dy * scale
        )
        torch.cuda.set_rng_state(state)
        got = torch.autograd.grad(situ_eden(*args, schedule=plan), args, dy * scale)
        assert all(torch.equal(x, y) for x, y in zip(expected, got, strict=True))


@gpu
@pytest.mark.parametrize("width", [128, 384, 1024])
def test_linear_pack_preserves_46_payload(width):
    # Include a warp spanning two rows, a non-power-of-two width,
    # and rows with equal peaks, outliers and zeros.
    torch.manual_seed(713)
    x = torch.randn((384, width), device="cuda", dtype=torch.bfloat16)
    x[::7] = 0
    x[1::7, ::8] = -16
    r = x.abs().amax(1).float().clamp_min(2**-12).sqrt()
    for mode, factors in (
        ("input_row", r),
        ("input_row", r.new_ones(384)),
        ("down_row", r.new_ones(384)),
    ):
        ref = _pack(x, factors, mode)
        got = _pack(x, factors, "linear_" + mode)
        for a, b in zip(ref, got, strict=True):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def test_specialized_grid_choices():
    from rtx.autotune.situ_eden import _search_space
    from rtx.experimental_situ_eden import SiTUSchedule

    cases = [
        ((2048, 768, 256), ("64x64", "64x64")),
        ((4096, 512, 1280), ("64x128", "64x128")),
        ((8192, 768, 1536), ("64x128", "")),
        ((8192, 1024, 2560), ("", "")),
    ]
    for (m, k, h), tiles in cases:
        plan, axes, update = _search_space(m, k, h, k, 170, True)
        assert plan.gate_stripe
        assert plan.linear_pack and not update(plan, "linear_pack", False).linear_pack
        assert update(plan, "down_k128", True).down_k128
        assert (plan.down_dw_tile, plan.gu_dw_tile) == tiles
        assert bool(tiles[0]) == ("down_dw_tile" in axes)
        assert bool(tiles[1]) == ("gu_dw_tile" in axes)
        assert "wide_refine" in axes["adjoint_path"]
        assert not update(plan, "bundle", "full_tiles").gate_stripe
        plain = update(plan, "gate_stripe", False)
        assert not plain.gate_stripe and not plain.gate_staged
        assert update(plain, "gate_staged", True).gate_path == "standard"
        assert update(plain, "gate_path", "tma") == plan
        assert update(plan, "gate_staged", False).gate_path == "standard"
        assert "pingpong" not in axes["gate_path"]

    middle, axes, update = _search_space(4096, 2048, 3072, 2048, 170, True)
    assert middle.gate_path == "tma" and "pingpong" in axes["gate_path"]
    assert update(middle, "gate_path", "pingpong").gate_path == "pingpong"
    wide, axes, update = _search_space(4096, 3072, 3072, 3072, 170, True)
    assert wide.gate_path == "pingpong"
    assert update(wide, "gate_warps", 8) == wide
    assert (
        "pingpong"
        not in _search_space(128, 2048, 128, 2048, 170, False)[1]["gate_path"]
    )
    with pytest.raises(ValueError, match="Invalid"):
        SiTUSchedule(gate_path="pingpong")

    with pytest.raises(ValueError, match="dW tile"):
        SiTUSchedule(gu_dw_tile="64x32")
    with pytest.raises(ValueError, match="Invalid"):
        SiTUSchedule(gate_stripe=1)
    with pytest.raises(ValueError, match="Invalid"):
        SiTUSchedule(gate_staged=True)
    with pytest.raises(ValueError, match="Invalid"):
        SiTUSchedule(linear_pack=1)
    with pytest.raises(ValueError, match="Invalid"):
        SiTUSchedule(down_k128=1)
    assert "down_k128" not in _search_space(2048, 768, 384, 768, 170, True)[1]
    x, gu, down = [
        torch.empty(size, dtype=torch.bfloat16, device="meta")
        for size in ((128, 256), (512, 256), (128, 256))
    ]
    with pytest.raises(ValueError, match="1x16"):
        situ_eden(x, gu, down, square=True, schedule=SiTUSchedule(gate_stripe=True))
    with pytest.raises(ValueError, match="1x16"):
        situ_eden(x, gu, down, square=True, schedule=SiTUSchedule(linear_pack=True))


@gpu
@pytest.mark.parametrize("path", ["tma", "pingpong", "pairs"])
@pytest.mark.parametrize("joint,restore", [(True, True), (False, False)])
def test_native_gate_layout_and_gradients(path, joint, restore):
    from dataclasses import replace

    from rtx.experimental_situ_eden import SiTUSchedule, _equalizer, _mm

    # Cross multiple native scale blocks and use a non-power-of-two width.
    args, dy = data(m=384, k=384, h=384, o=256)
    x, gu, _ = args
    r = _equalizer(x, 0.5)
    ones = r.new_ones(gu.shape[0])
    prefix = "linear_" if joint else ""
    a = _pack(x, r, "linear_native_row" if joint else "down_row")
    b = _pack(gu, ones, prefix + "gu_row")
    physical = gu.view(2, 384, 384).transpose(0, 1).reshape_as(gu)
    expected = _pack(physical, ones, prefix + "down_row")
    for original, actual in zip(expected, b, strict=True):
        assert torch.equal(original.view(torch.uint8), actual.view(torch.uint8))
    ref = _mm(_pack(x, r, "input_row"), _pack(gu, ones, "input_row"), 16, "gate_row", r)
    got = _mm(a, b, 16, "gate_" + path + "_row", r)
    for left, right in zip(ref, got, strict=True):
        assert torch.equal(left.view(torch.uint8), right.view(torch.uint8))

    control = SiTUSchedule(
        linear_pack=joint,
        joint_round=joint,
        pack_scales=joint,
        row_restore=restore,
        gate_stripe=True,
        gate_staged=True,
        batch_draws=joint,
        gu_tile="16x16" if joint else "8x4",
        x_tile="8x8",
    )
    state = torch.cuda.get_rng_state()
    y = situ_eden(*args, schedule=control)
    grad = torch.autograd.grad(y, args, dy)
    torch.cuda.set_rng_state(state)
    actual = situ_eden(*args, schedule=replace(control, gate_path=path))
    assert torch.equal(y, actual)
    for a, b in zip(grad, torch.autograd.grad(actual, args, dy), strict=True):
        assert torch.equal(a, b)


@gpu
def test_native_gate_unaligned_and_delayed():
    from rtx.experimental_situ_eden import DelayedSiTU, SiTUSchedule, _equalizer

    args, _ = data(m=384, k=128, h=256)
    x, gu, down = args

    def shifted(t):
        buf = t.new_empty(t.numel() + 1)[1:].view_as(t)
        return buf.copy_(t.detach())

    for src, eq, mode in (
        (x, _equalizer(x, 0.5), "linear_native_row"),
        (gu, x.new_ones(gu.shape[0], dtype=torch.float32), "linear_gu_row"),
    ):
        a, b = _pack(src, eq, mode), _pack(shifted(src), eq, mode)
        for u, v in zip(a, b, strict=True):
            assert torch.equal(u.view(torch.uint8), v.view(torch.uint8))

    plan = SiTUSchedule(
        gate_path="tma", linear_pack=True, gate_staged=True, gate_stripe=True
    )
    candidate = DelayedSiTU(*args, schedule=plan)
    control = DelayedSiTU(*args)
    for scale in (0.5, 2.0, 0.0):
        inputs = shifted(x * scale), shifted(gu), down
        assert torch.equal(control(*inputs), candidate(*inputs))
        assert torch.equal(control.history, candidate.history)


@gpu
def test_pingpong_persistent_gate_exchange():
    from rtx.experimental_situ_eden import _equalizer, _mm

    # More than three waves on a 5090. Force each group to reuse its half
    # of the shared buffer across multiple tiles, including an uneven tail.
    args, _ = data(m=4224, k=640, h=1152)
    x, gu, _ = args
    r = _equalizer(x, 0.5)
    a = _pack(x, r, "linear_native_row")
    b = _pack(gu, r.new_ones(gu.shape[0]), "linear_gu_row")
    ref = _mm(a, b, 16, "gate_tma_row", r)
    for _ in range(4):
        result = _mm(a, b, 16, "gate_pingpong_row", r)
        for left, right in zip(ref, result, strict=True):
            assert torch.equal(left.view(torch.uint8), right.view(torch.uint8))


def test_joint_peak_search():
    from rtx.autotune.situ_eden import _search_space
    from rtx.experimental_situ_eden import SiTUSchedule

    for alpha in (0, 0.5, 1, 0.25):
        plan, axes, update = _search_space(2048, 768, 256, 768, 170, True, alpha)
        assert plan.joint_peaks == ("joint_peaks" in axes) == (alpha != 0.25)
        assert not update(plan, "joint_peaks", False).joint_peaks
    with pytest.raises(ValueError, match="Invalid"):
        SiTUSchedule(joint_peaks=1)


@gpu
@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
def test_joint_peaks_exact(alpha):
    from rtx.experimental_situ_eden import _equalizer, _peaks

    # Exercise half-warp tails, dissimilar input/output widths, both clamps,
    # all-zero weights and a contiguous view with a two-byte storage offset.
    args, _ = data(m=640, k=384, h=128, o=256)
    x, gu, down = [t.detach() for t in args]
    x[0].zero_()
    x[1].fill_(2**-20)
    x[2].fill_(-(2**16))
    down.zero_()

    def reference(x, gu, down):
        r = _equalizer(x, alpha)
        peaks = (
            (x.abs().amax(1).float() / r).amax(),
            gu.abs().amax().float(),
            down.abs().amax().float(),
        )
        a, b, c = [p.clamp_min(1e-20) / 1536 for p in peaks]
        return (
            r,
            r.new_ones(2 * 128 + 256),
            torch.stack((a, b, r.new_tensor(1 / 16), c)),
        )

    for compiled in (False, True):
        expected = (
            torch.compile(reference, fullgraph=True) if compiled else reference
        )(x, gu, down)
        for src in (x, x.new_empty(x.numel() + 1)[1:].view_as(x).copy_(x)):
            result = _peaks(src, gu, down, alpha, compiled)
            for got, want in zip(result, expected, strict=True):
                torch.testing.assert_close(got, want, rtol=0, atol=0)


@gpu
def test_joint_gradient_peaks():
    from rtx.experimental_situ_eden import _gradient_peaks

    # The two MS-EDEN scale buffers have transposed contraction axes.
    x = torch.rand((384, 48), dtype=torch.bfloat16, device="cuda")
    w = torch.rand((768, 24), dtype=torch.bfloat16, device="cuda")
    x[-1, -1] = 2**12
    w[0, 0] = 2
    torch.library.opcheck(_gradient_peaks, (x, w))
    for a, b in ((x, w), (torch.zeros_like(x), w)):
        expected = torch.stack((a.amax(), b.amax())).float()
        torch.testing.assert_close(_gradient_peaks(a, b), expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="scale tiles"):
        _gradient_peaks(x, w[:-1])


@gpu
def test_joint_peak_opcheck():
    from rtx.experimental_situ_eden import _peaks

    args, _ = data(m=128, k=128, h=128, o=128)
    torch.library.opcheck(_peaks, (*[t.detach() for t in args], 0.5, False))


@gpu
@pytest.mark.parametrize(
    "alpha,square", [(0.0, True), (0.5, False), (1.0, False), (0.3, False)]
)
def test_joint_peak_outstanding_forwards(alpha, square):
    from rtx.experimental_situ_eden import SiTUSchedule

    args, dy = data(m=256, k=384, h=128, o=256)
    a = SiTUSchedule(joint_peaks=True, joint_round=True)

    def run(plan):
        first = situ_eden(*args, alpha=alpha, square=square, schedule=plan)
        second = situ_eden(
            args[0] * 2, args[1], args[2], alpha=alpha, square=square, schedule=plan
        )
        return first, second, *torch.autograd.grad((first, second), args, (dy, dy))

    state = torch.cuda.get_rng_state()
    ref = run(SiTUSchedule(joint_round=True))
    after = torch.cuda.get_rng_state()
    torch.cuda.set_rng_state(state)
    got = run(a)
    assert torch.equal(after, torch.cuda.get_rng_state())
    assert all(torch.equal(l, r) for l, r in zip(ref, got, strict=True))


@gpu
@pytest.mark.parametrize("path", ["strips", "wide_refine", "paired"])
def test_short_rotation_oracle(path):
    from rtx.experimental_situ_eden import SiTUSchedule

    args, dy = data()
    state = torch.cuda.get_rng_state()
    plan = SiTUSchedule(
        joint_round=True,
        batch_draws=True,
        adjoint_path=path,
        linear_pack=True,
        gate_stripe=True,
        gate_staged=True,
        gate_path="tma",
        joint_peaks=True,
        pack_scales=True,
        dy_tile="32x16",
        gu_tile="16x16",
        x_tile="32x16",
        z_tile="16x16",
    )
    y = situ_eden(*args, schedule=plan, rotation_size=16)
    actual = (y, *torch.autograd.grad(y, args, dy))
    torch.cuda.set_rng_state(state)
    with torch.no_grad():
        expected = reference(*args, dy, 0.5, False, batched=True, rotation_size=16)
    for a, b in zip(actual, expected, strict=True):
        error = (a.float() - b).norm() / b.norm()
        assert error < 0.025, error


@gpu
@pytest.mark.parametrize("n,k128", [(256, True), (768, False)])
def test_projection_pair(n, k128):
    from rtx.experimental_eden_projection import eden_projection

    torch.manual_seed(724)
    m, d = 512, 256
    x = torch.randn(m, d, device="cuda").bfloat16().requires_grad_()
    w = torch.randn(n, d, device="cuda").mul_(0.02).bfloat16().requires_grad_()
    dy = torch.randn(m, n, device="cuda").mul_(0.01).bfloat16()
    rng = torch.cuda.get_rng_state()
    y = eden_projection(x.view(2, -1, d), w, k128=k128).view(m, n)
    actual = (y, *torch.autograd.grad(y, (x, w), dy))
    torch.cuda.set_rng_state(rng)
    count = dy.numel() // 16
    coins, rx, rw = torch.rand(256 + 2 * count, device="cuda").split(
        (256, count, count)
    )
    sx, sw = (2 * (coins.view(2, 128) >= 0.5).float() - 1).unbind()

    def operand(t):
        f = t.float().abs().amax() / 1536
        return quant46(t.float(), f, False), f

    def grad(g, p, outer, sign, u):
        block = prepare_extended(rotate(g.float(), sign, 16))
        codes, scale = finalize_scales(
            block.corrected_scales, u.view_as(block.corrected_scales)
        )
        v = (block.values * codes.float().unsqueeze(-1) * scale).reshape_as(g)
        return v @ quant46(rotate(p.T, sign, 16), outer * 32, False).T

    with torch.no_grad():
        a, fa = operand(x)
        b, fb = operand(w)
        expected = (a @ b.T, grad(dy, b, fb, sx, rx), grad(dy.T, a, fa, sw, rw))
        for t, r in zip(actual, expected, strict=True):
            error = (t.float() - r).norm() / r.norm()
            assert error < 0.015, error
    for which in (0, 1):
        a, b = [t if i == which else t.detach() for i, t in enumerate((x, w))]
        out = eden_projection(a, b, k128=k128)
        vjp = torch.autograd.grad(out, (a, b)[which], dy)[0]
        assert torch.isfinite(vjp).all()


@gpu
def test_projection_joint_pack():
    from rtx.experimental_eden_projection import eden_projection

    x = torch.randn(512, 768, device="cuda").bfloat16()
    w = torch.randn(2304, 768, device="cuda").mul_(0.02).bfloat16()
    x[0, 0] = 12
    w[-1, -1] = -1.5
    x.requires_grad_()
    w.requires_grad_()
    dy = torch.randn(512, 2304, device="cuda").bfloat16()
    for fn in (
        eden_projection,
        torch.compile(
            eden_projection,
            fullgraph=True,
            dynamic=False,
            options={"triton.cudagraphs": False},
        ),
    ):
        outputs = []
        for packing in ("separate", "joint", "fixed"):
            torch.manual_seed(711)
            y = fn(x, w, packing=packing)
            outputs.append((y, *torch.autograd.grad(y, (x, w), dy)))
        for a, b, c in zip(*outputs, strict=True):
            assert torch.equal(a, b) and torch.equal(b, c)


def test_short_search_space():
    from rtx.autotune.situ_eden import _search_space

    with pytest.raises(ValueError, match="batched draws"):
        _search_space(8192, 768, 1536, 768, 170, False, rotation_size=16)
    for d in (512, 768, 1024):
        plan, axes, update = _search_space(
            8192, d, 1536, d, 170, True, rotation_size=16
        )
        assert plan.batch_draws and plan.joint_round
        assert "paired" in axes["adjoint_path"] and "joint_round" not in axes
        assert (
            "paired"
            not in _search_space(8192, d, 1536, d, 170, True)[1]["adjoint_path"]
        )
        for name, values in axes.items():
            for v in values:
                assert update(plan, name, v).joint_round


@gpu
@pytest.mark.parametrize("m,k", [(128, 128), (512, 768), (1024, 2304)])
def test_dual_gradient(m, k):
    from rtx.experimental_situ_eden import _dual_gradient, _prepare

    torch.manual_seed(42)
    sx, sw = torch.rand(2, 128, device="cuda")
    for shift in (0, 1):
        g = torch.empty(m * k + shift, dtype=torch.bfloat16, device="cuda")[
            shift:
        ].view(m, k)
        g.normal_()
        g[::11] = 0
        g[3::19] *= 128
        g[:, 7::41] *= 2**-14
        expected = (
            *_prepare(g, [sx], "dx", rotation_size=16),
            *_prepare(g, [sw], "dw", 32, 16, rotation_size=16),
        )
        for a, b in zip(_dual_gradient(g, sx, sw), expected, strict=True):
            assert torch.equal(a, b)


@gpu
def test_paired_dense_gradients():
    from rtx.experimental_eden_projection import eden_projection
    from rtx.experimental_situ_eden import SiTUSchedule

    args, dy = data(m=512, k=512, h=768, o=384)

    def dense(x, g, w, paired):
        plan = SiTUSchedule(
            batch_draws=True,
            joint_round=True,
            pack_scales=True,
            adjoint_path="paired" if paired else "wide_refine",
            joint_dy=paired,
            dy_tile="32x16",
            gate_path="tma",
            gate_stripe=True,
            gate_staged=True,
        )
        return situ_eden(x, g, w, schedule=plan, rotation_size=16)

    def proj(x, w, paired):
        return eden_projection(x, w, packing="fixed", joint_dy=paired)

    for fn, inputs in [
        (dense, args),
        (proj, (args[0], args[2][:, :512].contiguous().detach().requires_grad_())),
    ]:
        compiled = torch.compile(
            fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
        for i in range(2):
            with torch.no_grad():
                inputs[0].normal_()
                dy.normal_(std=0.01)
            results = []
            for flag in (False, True):
                torch.manual_seed(718 + i)
                y = compiled(*inputs, flag)
                results.append(
                    (y, *torch.autograd.grad(y, inputs, dy), torch.cuda.get_rng_state())
                )
            for a, b in zip(*results, strict=True):
                assert torch.equal(a, b)


@gpu
def test_dual_gradient_opcheck():
    from rtx.experimental_situ_eden import _dual_gradient

    x = torch.randn(128, 256, dtype=torch.bfloat16, device="cuda")
    sx, sw = torch.rand(2, 128, device="cuda")
    torch.library.opcheck(_dual_gradient, (x, sx, sw))
