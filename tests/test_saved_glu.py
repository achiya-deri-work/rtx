"""Saved gated products and standalone preactivations, with independent arithmetic checks."""
from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

import rtx
from tests.test_mxfp8_mlp import quantized


gpu = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
                         reason="SM12x required")


@pytest.fixture(scope="module", autouse=True)
def isolate_compiled_mlp_variants():
    # The storage/precision matrix specializes the same forward as unrelated
    # MLP suites. Leave their per-code Dynamo specialization budget intact.
    code = rtx.MXFP8MLP.forward.__code__
    torch._dynamo.reset_code(code)
    yield
    torch._dynamo.reset_code(code)



def tensor(*shape):
    return (torch.randn(*shape, dtype=torch.bfloat16, device="cuda") * .2).requires_grad_()


def close(a, b, tol=.025):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    assert (a.float() - b).norm() <= tol * b.float().norm() + 1e-6


def test_policy():
    for cls in (rtx.MXFP8GLU, rtx.MXFP8MLP, rtx.NVFP4MLP):
        with pytest.raises(ValueError, match="backward_state"):
            cls(128, 256, backward_state="anything")
        layer = cls(128, 256, backward_state="mxfp8")
        assert set(layer.state_dict()) == set(cls(128, 256).state_dict())
    with pytest.raises(ValueError, match="packed_output"):
        rtx.MXFP8GLU(128, 256, backward_state="mxfp8", output_format="mxfp8", packed_output=True)


@gpu
@pytest.mark.parametrize("activation", ["silu", "relu", "gelu", "situ"])
@pytest.mark.parametrize("output", ["bf16", "mxfp8"])
@pytest.mark.parametrize("state", ["bf16", "mxfp8"])
def test_down(activation, output, state):
    torch.manual_seed(214)
    gu, w = tensor(2, 17, 194), tensor(41, 97)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda v: (saved.append(v), v)[1], lambda v: v):
        y = rtx.glu_down(gu, w, activation=activation, hidden_dtype=output, backward_state=state)
    dy = torch.randn_like(y[:1]).expand_as(y)
    du, dw = torch.autograd.grad(y, (gu,w), dy)
    gate, up = gu.float().chunk(2, -1)
    if activation == "situ":
        product = (4*(gate/4).tanh()*gate.sigmoid()) * (25*(up/25).tanh())
    else:
        product = getattr(F, activation)(gate)*up
    dense = product.detach().view(-1,97)
    packed = quantized(dense).bfloat16()
    values = packed if output == "mxfp8" else dense.bfloat16()
    close(y, F.linear(values, w).view_as(y), .005)
    close(du, torch.autograd.grad(product, gu, (dy @ w).float())[0], .005)
    close(dw, dy.reshape(-1,41).T @ (packed if state=="mxfp8" else values), .005)
    if state == "mxfp8":
        assert [v.dtype for v in saved[-2:]] == [torch.float8_e4m3fn, torch.uint8]
        assert sum(v.numel() for v in saved[-2:]) == 34*4*33
        assert len(saved)==4


@gpu
@pytest.mark.parametrize("state", ["bf16","mxfp8"])
@pytest.mark.parametrize("prequant", [False, True])
@pytest.mark.parametrize("fmt", ["bf16","mxfp8"])
def test_standalone(state, prequant, fmt):
    torch.manual_seed(57)
    layer = rtx.MXFP8GLU(128,128,device="cuda",backward_state=state,output_format=fmt,
                         **({} if prequant else {"config":rtx.glu.DEFAULT_GLU_CONFIG}))
    x, w = tensor(2,64,128), layer.weight
    y = layer(x)
    with torch.no_grad():
        ref = layer(x)
    if fmt == "mxfp8":
        y, ref = y.dequantize(), ref.dequantize()
    torch.testing.assert_close(y, ref, rtol=0, atol=0)
    dy = torch.randn_like(y)
    dx, dw = torch.autograd.grad(y, (x, w), dy)
    z = quantized(x.detach().view(-1,128)) @ quantized(w.detach()).T
    gu = z.bfloat16()
    if state == "mxfp8":
        gu = quantized(gu).bfloat16()
    a,b = gu.float().requires_grad_().chunk(2,-1)
    dp = torch.cat(torch.autograd.grad(F.silu(a)*b, (a,b), dy.view(-1,128).float()),-1).bfloat16()
    close(dx, (quantized(dp) @ quantized(w.detach().T).T).bfloat16().view_as(x))
    close(dw, (quantized(dp.T) @ quantized(x.detach().view(-1,128).T).T).bfloat16())


@gpu
@pytest.mark.parametrize("kind", ["mx","prepared","nv","nv_bf16","bf16","bf16_gate"])
def test_mlp_state(kind):
    torch.manual_seed(812)
    factory = rtx.NVFP4MLP if kind.startswith("nv") else rtx.MXFP8MLP
    kwargs = {"precision":kind} if kind.startswith("bf16") else {}
    if kind == "nv_bf16":
        kwargs["config"] = replace(rtx.NVFP4MLPConfig(), hidden_dtype="bf16")
    if kind=="prepared":
        kwargs["config"] = replace(rtx.MXFP8MLPConfig(), gate_backend="prequant", down_backend="prequant")
    layer = factory(128,256,128,device="cuda",**kwargs)
    x, dy = tensor(2,64,128), tensor(1,64,128).detach().expand(2,-1,-1)
    values = (x, layer.gate_up_weight, layer.down_weight)
    ref = layer(x)
    ref.backward(dy)
    grads = tuple(t.grad for t in values)
    for state in ("bf16","mxfp8"):
        layer.backward_state=state
        saved = []
        with torch.autograd.graph.saved_tensors_hooks(lambda v: (saved.append(v), v)[1], lambda v:v):
            y = layer(x)
        close(y,ref,.001)
        got = torch.autograd.grad(y, values, dy)
        for index, (a,b) in enumerate(zip(got,grads)):
            lossy_dw = index == 2 and kind in ("bf16", "bf16_gate", "nv_bf16") and state == "mxfp8"
            close(a,b,.06 if lossy_dw else .005)
        if state=="mxfp8":
            packed = [v for v in saved if v.dtype in (torch.float8_e4m3fn,torch.uint8) and v.numel()]
            assert sorted(v.shape for v in packed)==[(128,8),(128,256)]
            assert not any(v.shape==(128,256) and v.dtype==torch.bfloat16
                           and v.data_ptr()!=layer.down_weight.data_ptr() for v in saved)


@gpu
@pytest.mark.parametrize("kind", ["down","standalone","mx","nv","cache_mx","cache_nv","bf16_gate"])
def test_fullgraph(kind, tmp_path):
    torch.manual_seed(371)
    args = (tensor(128,128),)
    if kind=="down":
        args = (tensor(128,256), tensor(128,128))
        def model(x,w):
            return rtx.glu_down(x,w,hidden_dtype="mxfp8")
    else:
        cls = {"nv":rtx.NVFP4MLP, "standalone":rtx.MXFP8GLU}.get(kind.removeprefix("cache_"), rtx.MXFP8MLP)
        kwargs = {"autotune": "cache", "autotune_cache_dir": tmp_path} if kind.startswith("cache_") else {}
        if kind == "bf16_gate":
            kwargs["precision"] = kind
        model = cls(128,128,device="cuda",backward_state="mxfp8", **kwargs)
    params = args if kind=="down" else (*args,*model.parameters())
    compiled = torch.compile(model, fullgraph=True, dynamic=False)
    for _ in range(2):
        with torch.no_grad():
            args[0].normal_()
        ref,y = model(*args),compiled(*args)
        dy = torch.randn_like(y)
        for a,b in zip((y,*torch.autograd.grad(y,params,dy)),(ref,*torch.autograd.grad(ref,params,dy))):
            close(a,b,.001)


@gpu
def test_opcheck():
    from rtx._saved_mlp import saved_mlp
    from rtx.mlp import _config_key, DEFAULT_MLP_CONFIG
    from rtx._glu_saved import _product, _product_grad, _unpack_bytes
    x, gu, w = tensor(128,128),tensor(256,128),tensor(128,128)
    torch.library.opcheck(saved_mlp, (x,gu,w,"silu",_config_key(DEFAULT_MLP_CONFIG),"mxfp8",False))
    z = gu.detach().T.contiguous()
    torch.library.opcheck(_product, (z, "silu", True, True))
    torch.library.opcheck(_product_grad, (z,w.detach(),"silu"))
    _,p,s = _product(z,"silu",True,True)
    torch.library.opcheck(_unpack_bytes, (p.view(torch.uint8),s,128))


@gpu
@pytest.mark.parametrize("kind", ["mx", "nv", "standalone"])
def test_outstanding_forwards_and_frozen_inputs(kind, tmp_path):
    torch.manual_seed(913)
    factory = {"mx": rtx.MXFP8MLP, "nv": rtx.NVFP4MLP, "standalone": rtx.MXFP8GLU}[kind]
    layer = factory(128, 128, device="cuda", backward_state="mxfp8",
                    autotune="cache", autotune_cache_dir=tmp_path)
    if kind != "standalone":
        layer.gate_up_weight.requires_grad_(False)
    w = layer.weight if kind == "standalone" else layer.down_weight
    xs = [tensor(128, 128).detach() for _ in range(2)]
    dys = [torch.randn_like(x) for x in xs]
    ys = [layer(x) for x in xs]
    for x, y, dy in zip(xs, ys, dys):
        dw, = torch.autograd.grad(y, w, dy)
        ref, = torch.autograd.grad(layer(x), w, dy)
        torch.testing.assert_close(dw, ref, rtol=0, atol=0)


@gpu
def test_ragged_standalone_and_down_only():
    torch.manual_seed(914)
    x, w, d = tensor(17, 35), tensor(194, 35), tensor(41, 97)
    y = rtx.mxfp8_glu(x, w.detach(), backward_state="mxfp8")
    assert torch.isfinite(torch.autograd.grad(y.sum(), x)[0]).all()
    y = rtx.mxfp8_mlp(x.detach(), w.detach(), d, backward_state="mxfp8")
    ref = rtx.mxfp8_mlp(x.detach(), w.detach(), d)
    dy = torch.randn_like(y)
    close(torch.autograd.grad(y, d, dy)[0], torch.autograd.grad(ref, d, dy)[0], .001)


@gpu
def test_compiled_packed_output():
    layer = rtx.MXFP8GLU(128, 128, device="cuda", backward_state="mxfp8", output_format="mxfp8")

    def f(x):
        return layer(x).dequantize()

    x, dy = tensor(128, 128), tensor(128, 128).detach()
    ref = f(x)
    result = torch.compile(f, fullgraph=True, dynamic=False)(x)
    close(result, ref, .001)
    for a, b in zip(torch.autograd.grad(result, (x, layer.weight), dy),
                    torch.autograd.grad(ref, (x, layer.weight), dy)):
        close(a, b, .001)


@gpu
@pytest.mark.parametrize("prequant", [False, True])
@pytest.mark.parametrize("h", [97, 128])
def test_direct_state_bytes_and_fused_derivative(prequant, h):
    from rtx._glu_saved import _with_state, _packed_product_grad, _product_grad, unpack_hidden
    from rtx._saved_mlp import _pack
    from rtx.glu import _config_key, DEFAULT_GLU_CONFIG, MXFP8GLUPrequantConfig
    from rtx._glu_inductor import LAUNCHERS
    torch.manual_seed(2026)
    m, k = 131, 128
    x, w = tensor(m,k).detach(), tensor(2*h,k).detach()
    key = _config_key(MXFP8GLUPrequantConfig() if prequant else DEFAULT_GLU_CONFIG)
    launcher = LAUNCHERS["silu", "bf16", key]
    assert launcher.can_pack_state(m, h, k, launcher.config)
    dense, _, gu, _ = _with_state(x, w, "silu", "bf16", key, "bf16")
    actual, _, packed, codes = _with_state(x, w, "silu", "bf16", key, "mxfp8")
    wanted, scales = _pack(gu.view(2*m,h))
    assert torch.equal(actual, dense)
    assert torch.equal(packed.view(torch.uint8), wanted.view(torch.uint8))
    assert torch.equal(codes, scales)
    dy = torch.randn_like(actual)
    for act in ("silu", "gelu", "relu"):
        ref = _product_grad(unpack_hidden(packed,codes,h).view(m,2*h), dy, act)
        assert torch.equal(_packed_product_grad(packed.view(torch.uint8), codes, dy, act), ref)


@gpu
@pytest.mark.parametrize("state", ["bf16", "mxfp8"])
def test_saved_overlap(state):
    x, w, d = tensor(128,128), tensor(256,128), tensor(128,128)
    dy = torch.randn_like(x)
    def run(overlap):
        cfg = rtx.MXFP8MLPConfig(backward_overlap=overlap)
        y = rtx.mxfp8_mlp(x,w,d,config=cfg,backward_state=state)
        return torch.autograd.grad(y, (x,w,d), dy)
    torch.testing.assert_close(run(True), run(False), rtol=0, atol=0)


@gpu
@pytest.mark.parametrize("direct", [True, False])
def test_deferred_state_pack_uses_selected_schedule(tmp_path, monkeypatch, direct):
    from rtx import _glu_inductor
    from rtx._glu_saved import _with_state
    from rtx._saved_mlp import _pack
    from rtx.glu import _config_key
    from rtx.configs.glu import MXFP8GLUPrequantConfig

    cfg = MXFP8GLUPrequantConfig()
    if not direct:
        cfg = replace(cfg, gemm=replace(cfg.gemm, tile_m=64, atom_layout_m=2, stages=2,
                                         glu_store="tma", glu_store_stages=1, tiles_per_cta=2))
    layer = rtx.MXFP8GLU(128,128,device="cuda",config=cfg,autotune="cache",
                          autotune_cache_dir=tmp_path,backward_state="mxfp8")
    key = _config_key(layer._first_hit_config)
    x, w = tensor(131,128).detach(), layer.weight.detach()
    calls = []
    build = _glu_inductor._separate_state_pack

    def observe(*args):
        calls.append(True)
        return build(*args)

    monkeypatch.setattr(_glu_inductor, "_separate_state_pack", observe)
    dense, _, gu, _ = _with_state(x, w, "silu", "bf16", key, "bf16")
    wanted, scales = _pack(gu.view(262, 128))
    for _ in range(2):
        y, _, data, codes = _with_state(x, w, "silu", "bf16", key, "mxfp8")
        assert torch.equal(dense, y)
        assert torch.equal(wanted.view(torch.uint8), data.view(torch.uint8))
        assert torch.equal(scales, codes)
    assert len(calls) == int(not direct)


@gpu
@pytest.mark.parametrize("kind", ["mx", "nv", "bf16_gate"])
def test_down_only_releases_input_and_preactivations(kind):
    torch.manual_seed(817)
    cls = rtx.NVFP4MLP if kind == "nv" else rtx.MXFP8MLP
    kwargs = {"precision": kind} if kind == "bf16_gate" else {}
    layer = cls(128, 256, device="cuda", backward_state="mxfp8", **kwargs)
    x, dy = tensor(2, 64, 128), tensor(1, 64, 128).detach().expand(2, -1, -1)
    ref, = torch.autograd.grad(layer(x), layer.down_weight, dy)
    layer.gate_up_weight.requires_grad_(False)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda v: (saved.append(v), v)[1], lambda v: v):
        y = layer(x.detach())
    assert all(v.dtype != torch.bfloat16 or v.data_ptr() == layer.down_weight.data_ptr() for v in saved)
    for out in (y, torch.compile(layer, fullgraph=True, dynamic=False)(x.detach())):
        dw, = torch.autograd.grad(out, layer.down_weight, dy)
        close(dw, ref, .001)


@gpu
@pytest.mark.parametrize("selection", ["off", "cache"])
@pytest.mark.parametrize("kind", ["mx", "nv"])
def test_saved_mlp_graphs_follow_changed_inputs(selection, kind, tmp_path):
    torch.manual_seed(518)
    cls = rtx.MXFP8MLP if kind == "mx" else rtx.NVFP4MLP
    layer = cls(128, 256, device="cuda", backward_state="mxfp8",
                autotune=selection, autotune_cache_dir=tmp_path)
    compiled = torch.compile(layer, fullgraph=True, dynamic=False, options={"triton.cudagraphs": True})
    x, dy = tensor(128, 128), tensor(128, 128).detach()
    params = (x, *layer.parameters())
    for _ in range(5):
        torch.compiler.cudagraph_mark_step_begin()
        with torch.no_grad():
            x.normal_()
            dy.normal_()
        ref = layer(x)
        y = compiled(x)
        close(y, ref, .001)
        for actual, expected in zip(torch.autograd.grad(y, params, dy),
                                    torch.autograd.grad(ref, params, dy), strict=True):
            close(actual, expected, .001)
        del ref, y, actual, expected
