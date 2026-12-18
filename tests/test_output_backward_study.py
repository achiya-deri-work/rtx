"""Independent decoded oracles for the packed projection backward study."""
import json

import pytest
import torch

from benchmarks.bench_output_backward import MX_TILES, attention, prepare, products
from rtx._qk_mxfp8_pv import _mx_pv_forward_packed, _pv_mx
from rtx.bwd_autotune import bwd_config_to_dict
from rtx.kernels.mxfp8_bwd import DEFAULT_SEPARATE_DECOMPOSED_MXFP8_BWD_CONFIG
from tests.test_mxfp8_self_attention import _check, cuda
from tests.test_qk_mxfp8_output import _rounded_rows


def _token_round(x, cuts, square):
    result = torch.empty_like(x, dtype=torch.float32)
    for lo, hi in zip(cuts, cuts[1:]):
        for start in range(lo, hi, 32):
            chunk = x[start:min(hi, start+32)].float()
            if square:
                groups = chunk.unflatten(1, (-1, 32))
                peak = groups.abs().amax((0, 2), keepdim=True)
            else:
                groups = chunk
                peak = groups.abs().amax(0, keepdim=True)
            scale = (peak / 448).log2().ceil().clamp_min(-126).exp2()
            result[start:start+len(chunk)] = ((groups / scale).to(torch.float8_e4m3fn).float()
                                               * scale).reshape_as(chunk)
    return result


@cuda
@pytest.mark.parametrize("d,kv,causal", [(64, 8, False), (128, 2, True)])
@pytest.mark.parametrize("mode", ["rescale", "square"])
def test_mx_projection_against_decoded_reference(tmp_path, d, kv, causal, mode):
    torch.manual_seed(424)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(bwd_config_to_dict(DEFAULT_SEPARATE_DECOMPOSED_MXFP8_BWD_CONFIG)))
    t = 1024
    cuts = [0, 0, 1, 32, 32, 345, 800, t]
    cu = torch.tensor(cuts, device="cuda", dtype=torch.int32)
    def packed(h):
        p = (torch.randn(t, h, d, device="cuda") * 32).to(torch.float8_e4m3fn)
        return p.view(torch.uint8), p.new_full((t, h, d // 32), 122, dtype=torch.uint8)

    args = (*packed(8), *packed(kv), *packed(kv), cu, cu, 512, d**-.5, causal, True, 0, 0, False)
    o, _, _, os = _pv_mx(*args, mode == "square")
    ref, _, _ = _mx_pv_forward_packed(*args)
    x = (o.view(torch.float8_e4m3fn).float() * (os.float()-127).exp2().repeat_interleave(32, -1))
    _check((x,), (ref,), .032)
    if mode == "square":
        for lo, hi in zip(cuts, cuts[1:]):
            for group in os[lo:hi].split(32):
                assert torch.equal(group, group[:1].expand_as(group))
    dy = torch.randn(t, 512, device="cuda", dtype=torch.bfloat16)
    dy[32] *= 4096
    dy[345:377] = 0
    weight = torch.randn(512, d*8, device="cuda", dtype=torch.bfloat16)
    do, dw = products(dy, weight, o, os, cu, mode, str(path))
    for variant in range(1, len(MX_TILES)):
        alt_do, alt_dw = products(dy, weight, o, os, cu, mode, str(path), variant)
        assert torch.equal(alt_do, do) and torch.equal(alt_dw, dw)
        alt = prepare(alt_do, o, os, cu, 512, variant)
        assert not alt[3].count_nonzero()
        assert torch.equal(alt[0].float(), prepare(do, o, os, cu, 512)[0].float())
        _check((alt[2],), (prepare(do, o, os, cu, 512)[2],), 1.e-6)
    wide = x.flatten(1)
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        expected_do = _rounded_rows(dy) @ _rounded_rows(weight.T).T
        expected_dw = _token_round(dy, cuts, False).T @ (_token_round(wide, cuts, False)
                                                         if mode == "rescale" else wide)
        _check((do, dw), (expected_do.bfloat16(), expected_dw.bfloat16()), .0006)
    finally:
        torch.set_float32_matmul_precision(previous)
    payload, scales, delta, zero = prepare(do, o, os, cu, 512)
    decoded = payload.float() * (scales.float()-127).exp2().repeat_interleave(32, -1)
    expected = _token_round(do, cuts, True).view_as(decoded)
    assert torch.equal(decoded, expected)
    _check((delta,), ((x * expected).sum(-1).T,), 1.e-6)
    assert not zero.count_nonzero()


@cuda
def test_study_baseline_matches_existing_attention():
    import rtx
    from benchmarks.bench_output_backward import BF_TILES, positions

    torch.manual_seed(316)
    layer = rtx.MXFP8SelfAttention(512, device="cuda")
    x = torch.randn((320, 512), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    args = positions([64, 0, 32, 63, 33, 64, 64], 64)

    def step(schedule):
        y = attention(x, layer, *args, "restore", "", schedule=schedule)
        return (y, *torch.autograd.grad(y, (x, *layer.parameters()), dy))

    ref = step(None)
    for i in range(len(BF_TILES)):
        _check(step((0, i)), ref)


@cuda
@pytest.mark.parametrize("d,embed", [(64, 512), (64, 1024), (128, 1024)])
def test_fused_matches_rescale_and_replays_ragged_offsets(tmp_path, d, embed):
    from benchmarks._fused_output_backward import FUSED_TILES

    torch.manual_seed(595)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(bwd_config_to_dict(DEFAULT_SEPARATE_DECOMPOSED_MXFP8_BWD_CONFIG)))
    t = 1024
    cu = torch.tensor([0, 0, 1, 32, 32, 345, 800, t], device="cuda", dtype=torch.int32)
    dy = torch.randn(t, embed, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(embed, d * 8, device="cuda", dtype=torch.bfloat16)
    o = (torch.randn(t, 8, d, device="cuda") * 32).to(torch.float8_e4m3fn).view(torch.uint8)
    codes = torch.randint(115, 129, (t, 8, d // 32), device="cuda", dtype=torch.uint8)
    dy[:32].zero_()
    dy[32] *= 512
    args = dy, weight, o, codes, cu

    def reference():
        do, dw = products(*args, "rescale", str(path))
        return (*prepare(do, o, codes, cu, 512), dw)

    def fused(variant):
        state, dw = products(*args, "fused", str(path), variant)
        return (*state, dw)

    def compare(actual, expected):
        for i, (x, y) in enumerate(zip(actual, expected, strict=True)):
            if i == 2:
                _check((x,), (y,), 1.e-6)
            else:
                assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        ref = reference()
        for variant in range(len(FUSED_TILES)):
            compare(fused(variant), ref)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = fused(0)
        cu.copy_(cu.new_tensor([0, 128, 233, 301, 501, 512, 512, 1024]))
        weight.normal_()
        dy.normal_()
        graph.replay()
        compare(captured, reference())
        stream.synchronize()
