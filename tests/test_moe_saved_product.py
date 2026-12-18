"""Gated-product-only retention on both sides of BalancedMoE."""
from dataclasses import replace

import pytest
import torch

import rtx
from rtx._moe_execution import layout, plan
from rtx.autotune.moe import make_moe_adapter, joint_recompute_seeds
from rtx.moe import DEFAULT_MOE_CONFIG, _config_key
from tests.test_moe_compiler_execution import cuda, _public, _result, _example, _check


def _config(shape, kind):
    config = replace(DEFAULT_MOE_CONFIG, training_state="saved_product")
    if kind == "separate":
        return config
    adapter = make_moe_adapter(shape, None, initial=config)
    joint = adapter.update_fn(config, "prepared.input_preparation", "indexed_transpose")
    joint = adapter.update_fn(joint, "prepared.route_gradient_epilogue", "fused")
    if kind == "reuse":
        return next(joint_recompute_seeds(shape, joint))
    return joint


def test_explicit_memory_contract():
    for kwargs in (dict(backend='torch'), dict(config=rtx.MXFP8MoEConfig(training_state="saved_mx"))):
        with pytest.raises(ValueError, match="saved products"):
            rtx.BalancedMoE(128, 4, 64, top_k=2, shared_hidden_features=64,
                             backward_state='mxfp8', **kwargs)
    with pytest.raises(ValueError, match='backward_state'):
        rtx.BalancedMoE(128, 4, 64, top_k=2, shared_hidden_features=64, backward_state='bad')
    shape = (384, 128, 4, 192, 2, 64)
    cfg = _config(shape, 'separate')
    assert make_moe_adapter(shape, None).rejection(cfg)
    adapter = make_moe_adapter(shape, None, initial=cfg)
    assert adapter.rejection(cfg) is None
    assert adapter.rejection(DEFAULT_MOE_CONFIG)
    assert make_moe_adapter(shape, None, initial=cfg, phase="forward").initial_config.training_state=="recompute"


@pytest.mark.parametrize('kind', ['separate', 'joint', 'reuse'])
def test_saved_product_handoff(kind):
    shape = (192, 128, 4, 96, 2, 64)
    cfg = _config(shape, kind)
    key = _config_key(cfg)
    _, _, _, views, out = layout(shape, key, 'product_forward')
    assert len(out) == 3 and all(views[idx][2] == -1 for idx in out)
    assert [views[i][:2] for i in out[1:]] == [
        ((4*96, 64), torch.float8_e4m3fn), ((4*96, 2), torch.uint8)]
    b = plan(layout(shape, key, 'product_backward')[0])[0]
    names = [s[1] for s in b.steps]
    assert names.count('compile_expert_reblock') == 1
    assert 'compile_dequant_hidden' not in names
    assert 'compile_expert_joint_recompute' not in names
    assert names.count('compile_saved_derivative') == int(kind != 'separate')
    assert not any(s[1]=='compile_expert_packed_gemm' and s[2][3]=='glu' for s in b.steps)


@cuda
@pytest.mark.parametrize('kind,n', [('separate', 192), ('separate', 63), ('joint', 190), ('reuse', 256)])
def test_saved_product_vjp(kind, n):
    from rtx._moe_reference import operational_reference
    operands, dy = _example((n, 128, 4, 2, 64))
    shape = (n, 128, 4, operands[3].size(1), 2, 64)
    cfg = _config(shape, kind)
    fn = _public(cfg)
    ref = operational_reference(*operands, dy)
    result = _result(fn, operands, dy)
    _check(result, ref)
    baseline = _result(_public(replace(cfg, training_state='recompute')), operands, dy)
    _check(result, baseline)
    assert torch.equal(result[0], baseline[0])
    y = fn(*operands)
    data, scales = y.grad_fn.saved_tensors[6:]
    for t in (data, scales):
        assert t.untyped_storage().nbytes()==t.nbytes
    other, other_dy = _example((n, 128, 4, 2, 64), seed=141)
    _check(_result(fn, other, other_dy), operational_reference(*other, other_dy))
    grad = torch.autograd.grad(y, (operands[0], operands[1], operands[2], operands[4]), dy)
    _check((y, *grad), ref)
    _check(_result(torch.compile(fn, fullgraph=True, dynamic=False), operands, dy), ref)


@cuda
def test_balanced_product_with_shared_and_changed_pack():
    from tests.test_moe_frontend import _close
    torch.manual_seed(167)
    def make(state):
        return rtx.BalancedMoE(128, 4, 64, top_k=2, shared_hidden_features=128, device='cuda',
                               autotune='off', backward_state=state)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        saved, ref = make('mxfp8'), make('recompute')
        with torch.no_grad():
            ref.router.projection_weight.normal_(0, .01)
        saved.load_state_dict(ref.state_dict())
        cu = torch.tensor([0, 63, 128, 192], device='cuda', dtype=torch.int32)
        x = torch.randn(192, 128, device='cuda', dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn_like(x)
        options = {'triton.cudagraphs': False}
        compiled = torch.compile(saved, fullgraph=True, dynamic=False, options=options)
        compiled_ref = torch.compile(ref, fullgraph=True, dynamic=False, options=options)

        def step(fn):
            y = fn(x, cu_seqlens=cu)
            return y, *torch.autograd.grad(y, (x, *fn.parameters()), dy)

        # Keep router arithmetic matched. Small differences in compiled
        # scores can change discrete expert assignments near a tie.
        _close(step(saved), step(ref))
        for _ in range(3):
            _close(step(compiled), step(compiled_ref))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = step(compiled)
        with torch.no_grad():
            x.normal_()
            cu[1] = 39
        graph.replay()
        _close(captured, step(compiled_ref))
        _close(step(saved), step(ref))
        with torch.no_grad():
            assert torch.equal(saved(x, cu_seqlens=cu), ref(x, cu_seqlens=cu))
    torch.cuda.current_stream().wait_stream(stream)


@cuda
def test_cold_to_bound_saved_product(tmp_path, monkeypatch):
    policy = rtx.AutotunePolicy.preset("quick", max_trials=2, max_seconds=90, allow_bf16_dw=False,
                                       samples=3, warmup=1, confirmation_repeats=0)
    model = rtx.BalancedMoE(128, 4, 64, top_k=2, shared_hidden_features=128, device="cuda",
                             backward_state="mxfp8", tuning_policy=policy, autotune_cache_dir=tmp_path)
    x = torch.randn(2, 64, 128, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    compiled = torch.compile(model, fullgraph=True, dynamic=False)
    y = compiled(x)
    grads = torch.autograd.grad(y, (x, *model.parameters()), torch.ones_like(y))
    from rtx import _mlp_autotune
    from rtx.autotune import moe

    def forbidden(*args, **kwargs):
        pytest.fail("bound shape must not tune or enter host selection")

    monkeypatch.setattr(_mlp_autotune, "_select", forbidden)
    monkeypatch.setattr(moe, "resolve_config", forbidden)
    y2 = compiled(x)
    result = torch.autograd.grad(y2, (x, *model.parameters()), torch.ones_like(y2))
    from tests.test_moe_frontend import _close
    _close((y, *grads), (y2, *result))


@cuda
@pytest.mark.parametrize('capacity', [96, 256])
def test_expert_reblock_preserves_bytes(capacity):
    from rtx._saved_mlp import _pack
    from rtx.mlp import _dequant_op
    from rtx.kernels.mxfp8_saved_dw import compile_expert_reblock

    torch.manual_seed(98)
    e, h = 3, 96
    source = torch.randn(e, capacity, h, dtype=torch.bfloat16, device="cuda")
    source[0, :32] = 0
    source[1, -32:, :32] = 448
    source[2, :32, :32] = 450
    data, codes = _pack(source.flatten(0, 1))
    reference = _dequant_op(data, codes, h).view(e, capacity, h).transpose(1, 2)
    expected, scales = _pack(reference.contiguous().flatten(0, 1))
    result, actual = torch.empty_like(expected), torch.empty_like(scales)
    compile_expert_reblock(e, capacity, h)(data, codes, result, actual)
    assert torch.equal(result.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(actual, scales)
