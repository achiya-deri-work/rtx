"""Native dO/dW, output grouping, dispatcher and recomputation boundaries."""
from dataclasses import replace

import pytest
import torch
import rtx
from rtx.kernels.qk_mxfp8_output_backward import projection_vjp
from tests.test_mxfp8_self_attention import _case, _check, cuda
from tests.test_mxfp8_cross_attention import _cross
from tests.test_output_backward_study import _token_round
from tests.test_qk_mxfp8_output import _rounded_rows


def test_opt_in():
    with pytest.raises(ValueError, match="output_backward"):
        rtx.MXFP8AttentionConfig(output_backward="mxfp8")
    assert rtx.MXFP8AttentionConfig(output_storage="mxfp8").output_backward == "bf16"


@cuda
@pytest.mark.parametrize("square", [True, False])
def test_decoded_vjp(square):
    torch.manual_seed(91)
    cuts = [0, 64, 129, 129, 130, 254, 256]
    cu = torch.tensor(cuts, device="cuda", dtype=torch.int32)
    layer, x, kw = _case()
    kw["cu_seqlens"] = cu
    layer.config = replace(layer.config, qkv_projection="combined",
                           output_storage="mxfp8_square" if square else "mxfp8")
    y = layer(x, **kw)
    w, o, *_, scales = y.grad_fn.saved_tensors
    dy = torch.randn_like(y)
    dy[129] *= 1024.
    decoded = o.view(torch.float8_e4m3fn).float() * (scales.float()-127).exp2().repeat_interleave(32, -1)
    if square:
        for a, b in zip(cuts, cuts[1:]):
            for tile in scales[a:b].split(32):
                assert torch.equal(tile, tile[:1].expand_as(tile))
    expected_do = (_rounded_rows(dy) @ _rounded_rows(w.T).T).bfloat16()
    expected = _token_round(expected_do, cuts, True).view_as(decoded)
    wide = decoded.flatten(1)
    dw = _token_round(dy, cuts, False).T @ (wide if square else _token_round(wide, cuts, False))
    for variant in range(3):
        (p, s, delta, dq), actual = projection_vjp(dy, w.detach(), o, scales, cu, square, variant, True)
        assert not dq.count_nonzero()
        do = p.float() * (s.float()-127).exp2().repeat_interleave(32, -1)
        _check((do, actual), (expected, dw.bfloat16()), .001)
        _check((delta,), ((do * decoded).sum(-1).T,), .00001)


@cuda
@pytest.mark.parametrize("storage,projection", [("mxfp8", "combined"), ("mxfp8_square", "separate")])
def test_fullgraph_replay(storage, projection):
    m, x, memory, kw = _cross([19, 104, 70], [22, 1, 95], 128, 2, True)
    m.config = replace(m.config, qkv_projection=projection, output_storage=storage, output_backward="mxfp8")
    compiled = torch.compile(m, fullgraph=True, dynamic=False)
    dy = torch.randn_like(x)
    def step(fn):
        y = fn(x, memory, **kw)
        return y, *torch.autograd.grad(y, (x, memory, *m.parameters()), dy)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _check(step(compiled), step(m), .015)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = step(compiled)
        kw["cu_seqlens_q"][1] = 45
        kw["cu_seqlens_k"][1] = 2
        graph.replay()
        _check(result, step(m), .015)
    torch.cuda.current_stream().wait_stream(stream)


@cuda
@pytest.mark.parametrize("projection", ["separate", "combined"])
def test_registered_backward(projection):
    from rtx._qk_mxfp8_output_backward import mx_backward
    layer, x, kw = _case()
    kw.update(cu_seqlens=torch.arange(0, 257, 64, device="cuda", dtype=torch.int32), max_seqlen=64)
    layer.config = replace(layer.config, output_storage="mxfp8", qkv_projection="combined",
                           output_backward="mxfp8")
    y = layer(x, **kw)
    w, o, maximum, inv, cu, v, vs, a, gain, sin, cos, q, qs, qr, k, ks, kr, os = (
        t.detach() for t in y.grad_fn.saved_tensors)
    prologue = [a, gain, sin, cos, qr, kr] if projection == "combined" else []
    args = (torch.randn_like(x), w, o, os, maximum, inv, cu, cu, q, qs, k, ks, v, vs,
            64, 64, False, 0, False, True, prologue)
    torch.library.opcheck(mx_backward, args)


@cuda
def test_frozen_output_and_tuning(tmp_path):
    layer, x, kw = _case(autotune="balanced", autotune_cache_dir=tmp_path)
    layer.out_proj.weight.requires_grad_(False)
    layer.config = replace(layer.config, output_storage="mxfp8", output_backward="mxfp8")
    layer.autotune_(x, **kw)
    layer(x, **kw).sum().backward()
    assert x.grad.isfinite().all() and layer.out_proj.weight.grad is None
