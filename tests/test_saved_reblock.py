"""Saved MXFP8 down-weight preparation must preserve both bytes and gradients."""
from dataclasses import replace
import pytest
import torch
import rtx

cuda = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
                          reason="SM12x required")


@pytest.fixture(scope="module", autouse=True)
def isolate_compiled_mlp_variants():
    # The storage/precision matrix specializes the same forward as unrelated
    # MLP suites. Leave their per-code Dynamo specialization budget intact.
    code = rtx.MXFP8MLP.forward.__code__
    torch._dynamo.reset_code(code)
    yield
    torch._dynamo.reset_code(code)



@cuda
@pytest.mark.parametrize("layout,m", [("mma128", 512), ("row_major", 160), ("row_major", 192), ("row_major", 512)])
def test_reblock_bytes(layout, m):
    from rtx._saved_mlp import _pack
    from rtx.mlp import _dequant_op
    from rtx.fp8_bwd import _resolve_partial_bwd_runner, _intern_bwd_config, DEFAULT_MXFP8_BWD_CONFIG
    from rtx._mlp_schedules import _materialized_pair
    from rtx.kernels.mxfp8_saved_dw import eligible, reblock
    torch.manual_seed(48)
    cfg = DEFAULT_MXFP8_BWD_CONFIG
    h, o = 384, 256
    if m % 128:
        assert not eligible(m, h, o, cfg)
    if layout == "row_major":
        cfg = _materialized_pair(cfg, o, h)
    assert eligible(m, h, o, cfg)
    x = torch.randn(m, h, device="cuda", dtype=torch.bfloat16)
    x[:32, :32] = 0
    x[32:64, 32:64] = 448
    x[64:96, 64:96] = 450
    dy = torch.randn(m, o, device="cuda", dtype=x.dtype)
    w = x.new_empty((o, h))
    data, scales = _pack(x)
    hidden = _dequant_op(data, scales, h)
    runner, *_ = _resolve_partial_bwd_runner(dy, hidden, w, _intern_bwd_config(cfg), "dw")
    runner.quantize(dy, hidden)
    values = [t.view(torch.uint8) for t in (runner.quantized_a,runner.quantized_b,
                                            runner.scales_a,runner.scales_b)]
    expected = [t.clone() for t in values]
    for warps in (0, 4, 8):
        for t in values:
            t.fill_(255)
        reblock(dy, data.view(torch.uint8), scales, runner, warps)
        for a, b in zip(values, expected, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    if layout == "mma128":
        # Contiguous views can have an offset incompatible with the vector loads.
        payload = data.view(torch.uint8)
        def shifted(t):
            return t.new_empty(t.numel() + 1)[1:].view_as(t).copy_(t)
        for grad, saved in ((shifted(dy), payload), (dy, shifted(payload))):
            for t in values:
                t.fill_(255)
            reblock(grad, saved, scales, runner, 4)
            for a, b in zip(values, expected, strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)


@cuda
@pytest.mark.parametrize("overlap", [False, True])
def test_reblock_training(overlap):
    torch.manual_seed(978)
    cfg = rtx.MXFP8MLPConfig(gate_backend="prequant", down_backend="prequant",
                             recompute_backend="prequant", backward_overlap=overlap)
    layer = rtx.MXFP8MLP(128, 256, config=cfg, device="cuda", backward_state="mxfp8")
    x = torch.randn(2, 256, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    def run(fn):
        y = fn(x)
        return y, *torch.autograd.grad(y, (x, *layer.parameters()), dy)
    ref = run(layer)
    layer.config = replace(cfg, saved_reblock=True)
    for fn in (layer, torch.compile(layer, fullgraph=True, dynamic=False)):
        torch.testing.assert_close(run(fn), ref, rtol=0, atol=0)


def test_training_cache_identity_and_config(tmp_path):
    from rtx._mlp_autotune import _runtime_variant
    base = rtx.MXFP8MLPConfig()
    fused = replace(base, saved_reblock=True)
    assert "saved_reblock" not in base.to_dict()
    assert "saved_reblock_warps" not in base.to_dict()
    with pytest.raises(ValueError, match="saved_reblock_warps"):
        replace(fused, saved_reblock_warps=2)
    assert type(base).from_dict(fused.to_dict()) == fused
    with pytest.raises(TypeError, match="saved_reblock"):
        replace(base, saved_reblock=1)
    for training, expected in [(True, 3), (False, 1)]:
        args = (512, "silu", training, base.to_dict(), False)
        assert _runtime_variant(*args) == _runtime_variant(*args, backward_state="recompute")
        assert len({_runtime_variant(*args, backward_state=s)
                    for s in ("recompute", "bf16", "mxfp8")}) == expected
    layer = rtx.MXFP8MLP(128, 128, device="cpu", autotune="balanced",
                         autotune_cache_dir=tmp_path, backward_state="mxfp8")
    with pytest.raises(ValueError, match="recompute"):
        layer.export_tuning_spec()
    assert layer.require_cached_() is layer


@pytest.mark.parametrize("m,state,fused", [(16384,"mxfp8",True), (14176,"mxfp8",True),
                                          (8224,"mxfp8",True), (16384,"bf16",False), (129,"mxfp8",False)])
def test_saved_search_space(monkeypatch, m, state, fused):
    from rtx.autotune import mlp
    monkeypatch.setattr(mlp, "_validate", lambda *a: None)
    monkeypatch.setattr(mlp, "_mlp_hardware", lambda _: {"multiprocessor_count": 170})
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kw: object())
    x, gu, down = [torch.empty(*shape, dtype=torch.bfloat16, device="meta")
                   for shape in ((m, 512), (1536, 512), (512, 768))]
    adapter = mlp.make_mlp_adapter(x, gu, down, backward_state=state,
                                    _reference_cache={"values": (x, None)})
    assert ("saved_reblock" in adapter.axes) == fused
    assert ("saved_gate_quant" in adapter.axes) == fused
    assert not {"gradient_quantization_path", "hidden_quantization", "backward_recompute"} & set(adapter.axes)
    base = adapter.initial_config
    assert adapter.config_id(base) == adapter.config_id(replace(base, backward_recompute="joint"))
    seeds = mlp.mlp_structural_seeds(adapter, "mxfp8", "train")
    assert seeds and all(adapter.rejection(c) is None for c in seeds)
    assert len({adapter.config_id(c) for c in seeds}) == len(seeds)
    assert all(c.gate_backend == c.down_backend == c.recompute_backend == "prequant" for c in seeds)
    if fused:
        warp = adapter.update_fn(seeds[0], "saved_reblock_warps", 4)
        assert warp in seeds and adapter.config_id(warp) != adapter.config_id(seeds[0])
        assert adapter.deserialize(adapter.serialize(warp)) == warp
        assert adapter.config_id(replace(base, saved_reblock=False, saved_reblock_warps=4)) == adapter.config_id(
            replace(base, saved_reblock=False))
        assert [c.gate_backward.dw.split_reduction for c in seeds[:2]] == [4, 8]
        assert all(c.saved_reblock for c in seeds[:2])
        assert all(c.saved_gate_quant for c in seeds[:2])
        assert adapter.rejection(adapter.update_fn(base, "saved_gate_quant", True)) is None
        assert all(c.gate_backward.dw.gemm.scale_layout == "mma128" for c in seeds[:2])
        assert seeds[0].gate_backward.dx.gemm.scale_layout == ("row_major" if m % 128 else "mma128")
        assert adapter.config_id(seeds[0]) != adapter.config_id(replace(seeds[0], saved_gate_quant=False))
        assert adapter.rejection(replace(seeds[0], saved_reblock=False))
        assert not any(c.saved_gate_quant and not c.saved_reblock for c in seeds)
        assert any(not c.saved_reblock for c in seeds)
        assert any(not c.backward_overlap and c.saved_reblock for c in seeds)
        assert adapter.config_id(base) != adapter.config_id(replace(base, saved_reblock=True))
        assert adapter.deserialize(adapter.serialize(seeds[0])) == seeds[0]
        challenger = mlp._mlp_bf16_dw_challenger(seeds[0])
        assert not challenger.saved_reblock
        assert not challenger.saved_gate_quant
        assert adapter.rejection(replace(challenger, saved_reblock=True))
    else:
        assert not any(c.saved_reblock for c in seeds)
        assert adapter.rejection(replace(base, saved_reblock=True))


@cuda
@pytest.mark.parametrize("m", [2048, 2080, 2112, 2144])
def test_saved_gate_exchange_replay(m, monkeypatch):
    """Cover zero through three padded scale groups on a changed graph input."""
    from rtx import _saved_mlp
    from rtx.autotune.mlp import make_mlp_adapter, mlp_structural_seeds

    torch.manual_seed(100 + m)
    layer = rtx.MXFP8MLP(128, 256, device="cuda", backward_state="mxfp8")
    x = torch.randn(m, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    adapter = make_mlp_adapter(x, *layer.parameters(), backward_state="mxfp8")
    cfg = mlp_structural_seeds(adapter, "mxfp8", "train")[0]
    assert cfg.saved_gate_quant
    calls = []
    original = _saved_mlp._prepare_gate

    def observe(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(_saved_mlp, "_prepare_gate", observe)

    def step():
        y = layer(x)
        return y, *torch.autograd.grad(y, (x, *layer.parameters()), dy)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        layer.config = cfg
        step()
        assert calls
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = step()
        layer.config = replace(cfg, saved_gate_quant=False, saved_reblock=False)
        for i in range(2):
            with torch.no_grad():
                x.normal_()
                dy.normal_()
                if i == 0:
                    x[-32:].zero_()
            expected = step()
            graph.replay()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.cuda.current_stream().wait_stream(stream)


@cuda
def test_selected_saved_cache_isolated_and_reused(tmp_path, monkeypatch):
    from rtx import _mlp_autotune as selection
    from rtx.autotune import mlp
    from rtx.kernels import mxfp8_saved_dw
    torch.manual_seed(371)
    policy = rtx.AutotunePolicy(max_trials=3, max_seconds=60, warmup=1, samples=3,
                               calls_per_sample=1, confirmation_repeats=0, allow_bf16_dw=False)
    layer = rtx.MXFP8MLP(128, 256, device="cuda", autotune="balanced", tuning_policy=policy,
                         autotune_cache_dir=tmp_path, backward_state="mxfp8")
    x = torch.randn(1024,128,device="cuda",dtype=torch.bfloat16,requires_grad=True)
    dy = torch.randn_like(x)
    def step():
        y = layer(x)
        return y, *torch.autograd.grad(y, (x, *layer.parameters()), dy)
    called = []
    original = mxfp8_saved_dw.reblock
    def observe(*args):
        called.append(True)
        return original(*args)
    monkeypatch.setattr(mxfp8_saved_dw, "reblock", observe)
    a = step()
    assert called  # The selected-direct evaluator actually ran the fused recipe.
    selection.SELECTIONS.clear()
    monkeypatch.setattr(mlp, "tune_mxfp8_mlp", lambda *a, **kw: pytest.fail("unexpected retune"))
    layer.require_cached_()
    torch.testing.assert_close(a, step(), rtol=0, atol=0)
    for state in ("bf16", "recompute"):
        layer.backward_state = state
        with pytest.raises(RuntimeError, match="requires a cached winner"):
            step()


@cuda
@pytest.mark.parametrize("m,all_grads", [(129,True), (160,True), (192,True), (256,False)])
def test_ineligible_reblock_falls_back(m, all_grads, monkeypatch):
    from rtx.kernels import mxfp8_saved_dw
    torch.manual_seed(186)
    layer = rtx.MXFP8MLP(128, 256, device="cuda", backward_state="mxfp8")
    if m in (160, 192):
        # Force the decomposed default key. The resolver will select fused tails.
        from rtx.fp8_bwd import DEFAULT_MXFP8_BWD_CONFIG
        layer.config = replace(layer.config, down_backward=DEFAULT_MXFP8_BWD_CONFIG)
    x = torch.randn(m, 128, device="cuda", dtype=torch.bfloat16, requires_grad=all_grads)
    dy = torch.randn_like(x)
    inputs = (x, *layer.parameters()) if all_grads else tuple(layer.parameters())
    def run():
        y = layer(x)
        return y, *torch.autograd.grad(y, inputs, dy)
    monkeypatch.setattr(mxfp8_saved_dw, "reblock", lambda *args: pytest.fail("unexpected reblock"))
    reference = run()
    layer.config = replace(layer.config, saved_reblock=True)
    torch.testing.assert_close(run(), reference, rtol=0, atol=0)


@cuda
def test_reblock_multiple_forwards_and_changed_graph_inputs():
    torch.manual_seed(912)
    config = rtx.MXFP8MLPConfig(gate_backend="prequant", down_backend="prequant",
                                recompute_backend="prequant", backward_overlap=True)
    layer = rtx.MXFP8MLP(128,256,device="cuda",config=config,backward_state="mxfp8")
    inputs = [torch.randn(512,128,device="cuda",dtype=torch.bfloat16,requires_grad=True) for _ in range(2)]
    dy = torch.randn_like(inputs[0])
    def step():
        y1, y2 = map(layer, inputs)
        return (y1, y2, *torch.autograd.grad((y2,y1), (*inputs,*layer.parameters()), (dy,-dy)))
    # Warm both autograd leaf accumulators and stream-local runner scratch
    # on the capture stream. Retain no default-stream graph across capture.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        reference = step()
        layer.config = replace(config, saved_reblock=True)
        torch.testing.assert_close(step(), reference, rtol=0, atol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = step()
        with torch.no_grad():
            inputs[0].neg_()
            dy.neg_()
        layer.config = config
        reference = step()
        graph.replay()
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    torch.cuda.current_stream().wait_stream(stream)


@cuda
@pytest.mark.parametrize("native,m", [(True, 160), (False, 512)])
def test_warp_reblock_boundaries(native, m):
    """Every finite E4M3 payload, signed zero, subnormal scales and partial MMA128 groups."""
    from rtx.kernels.mxfp8_saved import launch
    from rtx.kernels.mxfp8_saved_dw import Reblock, scale_groups
    from rtx.kernels.mxfp8_warp_reblock import WarpReblock

    h = 512
    count = m*h
    capacity = (m+127)//128*128 if native else m
    data = torch.arange(count, device="cuda").byte()
    data[(data & 127) == 127] = 0
    s = (torch.arange(count//32,device="cuda") // 8 % 255).byte()
    dy = torch.randn(count, device="cuda", dtype=torch.bfloat16)
    outputs = [data.new_empty(capacity*h//div) for div in (1,1,32,32)]
    launch(Reblock(native,h,groups=scale_groups(capacity)),m,h,dy,data,s,*outputs)
    expected = [t.clone() for t in outputs]
    for w in (4,8):
        for t in outputs:
            t.fill_(127)
        launch(WarpReblock(native,h,warps=w),m,h,dy,data,s,*outputs)
        for actual, ref in zip(outputs, expected, strict=True):
            torch.testing.assert_close(actual,ref,rtol=0,atol=0)
