"""Training-panel fast paths and dispatch boundaries."""

import pytest
import torch

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
SHAPES = [
    (4096, 512, 32, 512, 4, 128),
    (30720, 768, 60, 2048, 4, 256),
    (25600, 1024, 100, 1024, 4, 256),
]


def test_panel_guards():
    from rtx._moe_execution import layout, plan
    from rtx._nvfp4_moe import _config, _panel_schedule

    for n, d, e, c, k, h in SHAPES:
        shape = (n, d, e, c, k, h)
        rows, group = _panel_schedule(*shape)
        assert c % rows == 0 and e % group == 0
        assert _panel_schedule(n - 1, d, e, c, k, h) is None
        assert _panel_schedule(n, d, e, c + 128, k, h) is None
        assert _panel_schedule(n * 2, d, e, c, k // 2, h) is None
        key, *_, views, outputs = layout(shape, _config(k), "nvfp4_backward_panels")
        assert [views[i][0] for i in outputs] == [
            (n, d),
            (2 * e * h, d),
            (e * d, h),
            (e, c),
        ]
        assert [step[1] for step in plan(key)[0].steps] == [
            "compile_expert_quant",
            "compile_route_panels",
            "compile_backward_groups",
            "compile_token_reduce",
        ]


def test_split_scratch_bounds():
    pytest.importorskip("cutlass")
    from rtx.kernels.qk_output_dw import schedule

    for d in (512, 768, 1024):
        for n in (4 * d, 8 * d, 8 * d + 128, 10 * d, 30 * d):
            op = schedule(n, d)
            assert op.split * d <= n and n % (op.k * op.split) == 0
            assert d % op.m == d % op.n == 0
        for n in (4 * d - 128, 8 * d + 1, 2**31):
            assert schedule(n, d) is None
    assert schedule(8192, 640) is None


def bf(*shape):
    return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")


@gpu
@pytest.mark.parametrize(
    ("n", "d", "h"),
    [
        (2048, 512, 8),
        (4096, 512, 8),
        (3072, 768, 12),
        (8192, 1024, 8),
        (2051, 512, 8),
        (2048, 512, 4),
    ],
)
def test_packed_output_vjp(n, d, h):
    from rtx.kernels.qk_mxfp8_output import output_linear
    from rtx.kernels.qk_mxfp8_projection import dgrad_zero_dq, packed_output_dw_dgrad

    torch.manual_seed(314)
    dy = bf(n, d)
    w = bf(d, d) / 32
    o = (bf(n, h, d // h) * 16).to(torch.float8_e4m3fn).view(torch.uint8)
    s = torch.randint(119, 126, (n, h, d // h // 32), device="cuda", dtype=torch.uint8)
    cu = torch.tensor([0, 483, n], device="cuda", dtype=torch.int32)
    dense = (
        o.view(torch.float8_e4m3fn).float()
        * torch.exp2(s.float() - 127).repeat_interleave(32, -1)
    ).view(n, d)
    reference = dy.float().T @ dense
    dw, *got = packed_output_dw_dgrad(dy, w, o, s, cu, n - 483)
    assert dw.dtype == torch.bfloat16
    assert (dw.float() - reference).norm() / reference.norm() < 0.002
    if (n, d, h) == (2048, 512, 8):
        torch.library.opcheck(packed_output_dw_dgrad, (dy, w, o, s, cu, n - 483))
        offset = dy.new_empty(dy.numel() + 1)[1:].view_as(dy)
        offset.copy_(dy)
        fallback = packed_output_dw_dgrad(offset, w, o, s, cu, n - 483)
        assert torch.equal(fallback[0], output_linear(o, s, None, offset, True))
    if n % 128:
        assert torch.equal(dw, output_linear(o, s, None, dy, True))
    for x, y in zip(got, dgrad_zero_dq(dy, w, o, cu, n - 483, True, s), strict=True):
        assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))
    assert torch.count_nonzero(got[-1]) == 0


@gpu
@pytest.mark.parametrize("shape", SHAPES)
def test_expert_panel_gradients(shape):
    from rtx._nvfp4_moe import _config, _run, _striped_backward

    torch.manual_seed(813)
    n, d, e, c, k, h = shape
    inverse = torch.randperm(e * c, device="cuda").view(n, k)
    ids = (inverse.flatten().argsort() // k).view(e, c)
    ids[:, 127::128] = -1
    inverse[::97, 0] = -1
    args = [
        bf(n, d),
        bf(2 * e * h, d),
        bf(e * d, h),
        ids,
        torch.rand(e, c, device="cuda"),
        inverse,
        torch.randn(n, d, device="cuda"),
        bf(e * c, 2 * h),
        bf(e * c, h),
        bf(e * c, d),
    ]
    old = "nvfp4_backward_striped" if _striped_backward(*shape) else "nvfp4_backward"
    for grad in (args[6], bf(n, d)):
        args[6] = grad
        # The ordinary movement kernel only accepts FP32 dY. The BF16
        # residual path uses the existing fast backward instead.
        reference = "nvfp4_backward_fast" if grad.dtype == torch.bfloat16 else old
        ref = _run(shape, _config(k), reference, args)
        got = _run(shape, _config(k), "nvfp4_backward_panels", args)
        for x, y in zip(ref, got, strict=True):
            assert y.isfinite().all() and torch.equal(x, y)
