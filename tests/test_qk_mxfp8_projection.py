"""Numerical and packing contracts for the private projection dgrad."""

import pytest
import torch
import triton

from rtx.kernels.qk_mxfp8_packed import pack_value_gradient_operand
from rtx.kernels.qk_mxfp8_projection import (
    output_projection_dgrad,
    packed_output_projection_dgrad,
    packed_output_projection_dgrad_delta,
)


requires_sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="the MXFP8 projection prototype requires SM120",
)


def _check_packed_bytes(wide, data, scales):
    d = wide.shape[-1]
    rows = wide.numel() // d
    expected_data = torch.empty_like(data)
    expected_scales = torch.empty_like(scales)
    if rows:
        pack_value_gradient_operand[(triton.cdiv(rows, 32),)](
            wide, expected_data, expected_scales, rows, d, 32,
        )
    assert torch.equal(data.view(torch.uint8), expected_data.view(torch.uint8))
    assert torch.equal(scales, expected_scales)


@pytest.mark.parametrize("leading,k,heads,d,offset", [
    ((2, 293), 128, 4, 64, 0),
    ((131,), 257, 3, 32, 0),
    ((9,), 160, 3, 128, 1),
    ((), 7, 1, 32, 0),
    ((0,), 65, 4, 64, 0),
    ((11,), 0, 3, 64, 0),
])
@requires_sm120
def test_projection_epilogue(leading, k, heads, d, offset):
    device = torch.device("cuda")
    dtype = torch.bfloat16
    rng = torch.Generator(device=device).manual_seed(487)
    grad = torch.randn((*leading, k), device=device, dtype=dtype, generator=rng)
    weight = torch.randn((k * heads * d + offset,), device=device, dtype=dtype, generator=rng)
    weight = weight[offset:].view(k, heads * d)

    wide, data, scales = output_projection_dgrad(grad, weight, d)
    baseline, data_bf16, scales_bf16 = output_projection_dgrad(grad, weight, d, pack=False)
    assert data_bf16 is None and scales_bf16 is None
    assert wide.shape == data.shape == (*leading, heads, d)
    assert scales.shape == (*leading, heads, d // 32)
    assert wide.dtype == torch.bfloat16 and data.dtype == torch.float8_e4m3fn
    assert scales.dtype == torch.uint8
    assert wide.is_contiguous() and data.is_contiguous() and scales.is_contiguous()
    assert torch.equal(wide.view(torch.int16), baseline.view(torch.int16))
    _check_packed_bytes(wide, data, scales)

    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        expected = (grad.float() @ weight.float()).reshape_as(wide).to(torch.bfloat16)
    finally:
        torch.set_float32_matmul_precision(previous)
    assert torch.isfinite(wide).all()
    if wide.numel():
        error = wide.float() - expected.float()
        assert error.norm() <= 0.002 * expected.float().norm() + 1e-5
        assert error.abs().max() <= 0.01 * expected.float().abs().max() + 1e-5


@requires_sm120
def test_projection_packs_the_emitted_bf16_under_graph_replay():
    grad = torch.tensor([[1., 0.25]], device="cuda", dtype=torch.bfloat16)
    weight = torch.ones((2, 64), device="cuda", dtype=torch.bfloat16)
    weight[0, :32] = 448
    weight[0, 32:] = -448

    packed_output_projection_dgrad(grad, weight, 64)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wide, data, scales = packed_output_projection_dgrad(grad, weight, 64)

    # FP32 values of 448.25 and -447.75 both round to magnitude 448 in BF16.
    # Quantization from the unrounded accumulator would choose scale 128 in the first block.
    graph.replay()
    torch.testing.assert_close(wide[0, 0, :32], torch.full_like(wide[0, 0, :32], 448))
    torch.testing.assert_close(wide[0, 0, 32:], torch.full_like(wide[0, 0, 32:], -448))
    assert scales.flatten().tolist() == [127, 127]
    _check_packed_bytes(wide, data, scales)

    grad[0, 1] = 2
    graph.replay()
    assert scales.flatten().tolist() == [128, 127]
    _check_packed_bytes(wide, data, scales)


def test_projection_op_meta_contract():
    grad = torch.empty((3, 67, 128), dtype=torch.bfloat16, device="meta")
    weight = torch.empty((128, 256), dtype=torch.bfloat16, device="meta")
    args = (grad, weight, 64)
    expected = [((3, 67, 4, 64), torch.bfloat16), ((3, 67, 4, 64), torch.float8_e4m3fn),
                ((3, 67, 4, 2), torch.uint8)]
    for result, (shape, dtype) in zip(packed_output_projection_dgrad(*args), expected, strict=True):
        assert result.shape == shape and result.dtype == dtype
        assert result.device == grad.device and result.is_contiguous()
    torch.library.opcheck(packed_output_projection_dgrad, args)


@requires_sm120
@pytest.mark.parametrize("lengths", [(64, 64), (31, 0, 67, 3)])
def test_projection_square_scales_are_sequence_local(lengths):
    grad = torch.randn(sum(lengths), 128, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(128, 192, device="cuda", dtype=torch.bfloat16)
    grad[lengths[0]:] *= 64
    offsets = torch.tensor((0, *lengths), device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
    do, data, codes = packed_output_projection_dgrad(grad, weight, 64, offsets, max(lengths))
    torch.testing.assert_close(do.flatten(1), grad @ weight, rtol=.01, atol=.02)
    for x, packed, scales in zip(do.split(lengths), data.split(lengths), codes.split(lengths), strict=True):
        for block, payload, code in zip(x.split(32), packed.split(32), scales.split(32), strict=True):
            if not block.numel():
                continue
            groups = block.float().unflatten(-1, (-1, 32))
            exp = (groups.abs().amax((0, 3)) / 448).log2().ceil().clamp_min(-126)
            ref = (groups * (-exp).exp2()[None, :, :, None]).to(torch.float8_e4m3fn).flatten(-2)
            assert torch.equal(payload.view(torch.uint8), ref.view(torch.uint8))
            assert torch.equal(code, (exp + 127).to(torch.uint8).expand_as(code))


def test_projection_delta_op_meta_contract():
    grad = torch.empty((293, 128), dtype=torch.bfloat16, device="meta")
    weight = torch.empty((128, 512), dtype=torch.bfloat16, device="meta")
    out = torch.empty((293, 4, 128), dtype=torch.bfloat16, device="meta")
    offsets = torch.empty(4, dtype=torch.int32, device="meta")
    args = (grad, weight, out, 128, offsets, 192)
    expected = [((293, 4, 128), torch.float8_e4m3fn), ((293, 4, 4), torch.uint8), ((293, 4), torch.float32)]
    for result, (shape, dtype) in zip(packed_output_projection_dgrad_delta(*args), expected, strict=True):
        assert result.shape == shape and result.dtype == dtype
        assert result.device == grad.device and result.is_contiguous()
    torch.library.opcheck(packed_output_projection_dgrad_delta, args)
    torch.library.opcheck(packed_output_projection_dgrad_delta, (*args, True))


@requires_sm120
@pytest.mark.parametrize("lengths,heads,d,k", [((31, 0, 67, 3), 3, 64, 128), ((64, 64), 2, 128, 128), (None, 2, 64, 17)])
def test_projection_fused_delta_matches_materialized_dgrad(lengths, heads, d, k):
    rows = sum(lengths) if lengths is not None else 17
    rng = torch.Generator(device="cuda").manual_seed(4331)
    grad = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16, generator=rng)
    weight = torch.randn(k, heads * d, device="cuda", dtype=torch.bfloat16, generator=rng)
    out = torch.randn(rows, heads, d, device="cuda", dtype=torch.bfloat16, generator=rng)
    offsets, max_q = None, 0
    if lengths is not None:
        offsets = torch.tensor((0, *lengths), device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
        max_q = max(lengths)
    wide, expected_data, expected_codes = packed_output_projection_dgrad(grad, weight, d, offsets, max_q)
    data, codes, delta = packed_output_projection_dgrad_delta(grad, weight, out, d, offsets, max_q)
    assert torch.equal(data.view(torch.uint8), expected_data.view(torch.uint8))
    assert torch.equal(codes, expected_codes)
    torch.testing.assert_close(delta, (wide.float() * out.float()).sum(-1), rtol=1e-5, atol=1e-4)
    packed, scales, got = packed_output_projection_dgrad_delta(grad, weight, out, d, offsets, max_q, True)
    assert torch.equal(packed.view(torch.uint8), expected_data.view(torch.uint8))
    assert torch.equal(scales, expected_codes)
    restored = expected_data.float() * torch.exp2(expected_codes.float() - 127).repeat_interleave(32, -1)
    torch.testing.assert_close(got, (restored * out.float()).sum(-1), rtol=1e-5, atol=1e-4)



@requires_sm120
def test_projection_fused_delta_reduces_bf16_rounded_values():
    grad = torch.tensor([[1., 0.25]], device="cuda", dtype=torch.bfloat16)
    weight = torch.ones((2, 128), device="cuda", dtype=torch.bfloat16)
    weight[0, :64] = 448
    weight[0, 64:] = -448
    out = torch.ones((1, 2, 64), device="cuda", dtype=torch.bfloat16)
    _, codes, delta = packed_output_projection_dgrad_delta(grad, weight, out, 64)
    assert codes.flatten().tolist() == [127, 127, 127, 127]
    assert delta.tolist() == [[64 * 448, -64 * 448]]
