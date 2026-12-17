"""Independent checks for the experimental SM120 MXFP8 value product."""

import math

import pytest
import torch
import torch.nn.functional as F

from rtx._qk_mxfp8_pv import _mx_pv_forward_packed, mx_pv_forward, pack_mx_pv_value


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="native MXFP8 PV requires SM120",
)


@pytest.fixture(autouse=True)
def fp32_reference_precision():
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


def _operand(tokens, heads, d):
    data = (torch.randn((tokens, heads, d), device="cuda") * 8).to(torch.float8_e4m3fn)
    codes = torch.randint(122, 126, (tokens, heads, d // 32), dtype=torch.uint8, device="cuda")
    return data.view(torch.uint8), codes


def _offsets(lengths):
    return torch.tensor([0, *lengths], dtype=torch.int32, device="cuda").cumsum(0, dtype=torch.int32)


def _decode(data, codes):
    groups = data.view(torch.float8_e4m3fn).float().unflatten(-1, (-1, 32))
    return (groups * torch.exp2(codes.float() - 127)[..., None]).flatten(-2)


def _square_v(v):
    tokens, heads, d = v.shape
    padded = F.pad(v.float(), (0, 0, 0, 0, 0, (-tokens) % 32))
    groups = padded.reshape(-1, 32, heads, d // 32, 32)
    amax = groups.abs().amax(dim=(1, 4), keepdim=True)
    log_scale = (amax / 448).log2().ceil().clamp_min(-126)
    scale = log_scale.exp2()
    payload = (groups / scale).to(torch.float8_e4m3fn).reshape_as(padded)[:tokens]
    codes = (log_scale.squeeze(-1).squeeze(1) + 127).to(torch.uint8)
    return payload, codes.repeat_interleave(32, dim=0)[:tokens]


def _inputs(qlens, klens, d, heads, kv_heads):
    q, qs = _operand(sum(qlens), heads, d)
    k, ks = _operand(sum(klens), kv_heads, d)
    v = torch.randn((sum(klens), kv_heads, d), dtype=torch.bfloat16, device="cuda")
    return q, qs, k, ks, v


@pytest.mark.parametrize("d", [64, 128])
def test_paired_statistics_layout(d):
    lengths = (65, 0, 127)
    cu = _offsets(lengths)
    q, qs, k, ks, v = _inputs(lengths, lengths, d, 8, 2)
    # Both paths can read the same sequence-local square scales.
    qs.fill_(123)
    ks.fill_(123)
    data, scales = pack_mx_pv_value(v, cu, 127)
    args = (q, qs, k, ks, data.view(torch.uint8), scales, cu, cu, 127, d ** -.5, False)
    dense = _mx_pv_forward_packed(*args)
    paired = _mx_pv_forward_packed(*args, True)
    for actual, expected in zip(paired[1:], dense[1:], strict=True):
        assert actual.is_contiguous()
        torch.testing.assert_close(actual, expected.T)
    torch.library.opcheck(_mx_pv_forward_packed, (*args, True))


def _reference(raw, qlens, klens, scale):
    q, qs, k, ks, v = raw
    q_parts = _decode(q, qs).split(qlens)
    k_parts = _decode(k, ks).split(klens)
    heads, kv_heads = q.shape[1], k.shape[1]
    outputs, maxima, inverses = [], [], []
    for qi, ki, vi in zip(q_parts, k_parts, v.split(klens)):
        nq, nk = len(qi), len(ki)
        if not nq or not nk:
            outputs.append(torch.zeros_like(qi))
            maxima.append(torch.zeros_like(qi[..., 0]))
            inverses.append(torch.zeros_like(qi[..., 0]))
            continue
        vi = _decode(*_square_v(vi)).repeat_interleave(heads // kv_heads, dim=1)
        ki = ki.repeat_interleave(heads // kv_heads, dim=1)
        logits = torch.einsum("ihd,jhd->hij", qi, ki) * scale
        row = torch.arange(nq, device=q.device)
        col = torch.arange(nk, device=q.device)
        visible = col[None, :] <= row[:, None] + nk - nq
        scores = logits.masked_fill(~visible, -torch.inf)

        # Compute each rounded numerator term in its tile's running-max frame,
        # then bring all terms into the final frame in one vectorized reduction.
        tile_scores = F.pad(scores, (0, (-nk) % 64), value=-torch.inf).unflatten(-1, (-1, 64))
        tile_frame = tile_scores.amax(-1).cummax(-1).values
        tile_center = tile_frame.masked_fill(~torch.isfinite(tile_frame), 0.)
        tile_exp = (tile_scores - tile_center[..., None]).exp()
        tile_round = (tile_exp * 256.).to(torch.float8_e4m3fn).float() / 256.
        maximum = tile_center[..., -1]
        corrections = (tile_center - maximum[..., None]).exp()
        rounded = (tile_round * corrections[..., None]).flatten(-2)[..., :nk]
        denom = (scores - maximum[..., None]).exp().sum(-1)
        inv = denom.reciprocal().masked_fill(denom == 0, 0.)
        outputs.append(torch.einsum("hij,jhd->ihd", rounded * inv[..., None], vi))
        maxima.append(maximum.T)
        inverses.append(inv.T)
    out = torch.cat(outputs).to(torch.bfloat16)
    return out, torch.cat(maxima), torch.cat(inverses)


def _assert_close(actual, ref):
    out, maximum, inv = actual
    want_out, want_maximum, want_inv = ref
    assert torch.isfinite(out).all()
    torch.testing.assert_close(maximum, want_maximum, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(inv, want_inv, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(out, want_out, atol=.002, rtol=.008)
    assert (out.float() - want_out.float()).norm() <= .002 * want_out.float().norm() + 1e-6


@pytest.mark.parametrize("d,kv_heads", [(64, 2), (128, 8)])
def test_square_pack_and_pv(d, kv_heads):
    torch.manual_seed(117)
    qlens, klens = [0, 90, 32, 67, 1], [17, 69, 0, 134, 1]
    raw = _inputs(qlens, klens, d, 8, kv_heads)
    v = raw[-1]
    v[:17].zero_()
    v[17:86, :, 32:] *= 1e3
    v[-1, :, :32] *= 1e-3
    cuq, cuk = _offsets(qlens), _offsets(klens)
    pack = pack_mx_pv_value(v, cuk, max(klens))
    v_pairs = [_square_v(vi) for vi in v.split(klens) if len(vi)]
    want_data = torch.cat([data.view(torch.uint8) for data, _ in v_pairs])
    want_scales = torch.cat([codes for _, codes in v_pairs])
    torch.testing.assert_close(pack[0].view(torch.uint8), want_data, atol=0, rtol=0)
    torch.testing.assert_close(pack[1], want_scales, atol=0, rtol=0)
    args = (*raw, cuq, cuk, max(qlens), max(klens), 1. / math.sqrt(d))
    ref = _reference(raw, qlens, klens, args[-1])
    _assert_close(mx_pv_forward(*args, packed_v=pack), ref)
    if d == 64:
        # A contiguous byte payload can still have an unaligned base address.
        k = raw[2]
        unaligned = k.new_empty(k.numel() + 1)[1:].view_as(k)
        unaligned.copy_(k)
        _assert_close(mx_pv_forward(*args[:2], unaligned, *args[3:], packed_v=pack), ref)


def test_tma_tail_isolation():
    torch.manual_seed(41)
    qlens = klens = [67, 42]
    raw = _inputs(qlens, klens, 128, 8, 8)
    offsets = _offsets(qlens)
    args = (*raw, offsets, offsets, 67, 67, 1. / math.sqrt(128))
    previous = mx_pv_forward(*args)
    raw[2][67:].fill_(127)
    raw[-1][67:].fill_(torch.nan)
    out = mx_pv_forward(*args)
    for actual, ref in zip(out, previous):
        torch.testing.assert_close(actual[:67], ref[:67], atol=0, rtol=0)


def test_fullgraph_and_offset_replay():
    torch.manual_seed(197)
    qlens, klens = [1, 129], [97, 33]
    raw = _inputs(qlens, klens, 64, 8, 2)
    cuq, cuk = _offsets(qlens), _offsets(klens)
    opts = (130, 130, .125)
    fn = torch.compile(mx_pv_forward, fullgraph=True)
    args = (*raw, cuq, cuk, *opts)
    _assert_close(fn(*args), _reference(raw, qlens, klens, opts[-1]))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn(*args)
    for qcut, kcut in [(0, 130), (7, 0), (65, 82)]:
        cuq[1] = qcut
        cuk[1] = kcut
        graph.replay()
        _assert_close(output, _reference(raw, [qcut, 130 - qcut], [kcut, 130 - kcut], opts[-1]))
