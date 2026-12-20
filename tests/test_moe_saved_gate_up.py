"""Storage contract, saved-state oracle, and first-hit/compiled equivalence."""
from dataclasses import replace
import math

import pytest
import torch

import rtx
from rtx._moe_execution import layout, plan
from rtx._moe_reference import operational_reference
from rtx.autotune.moe import make_moe_adapter
from rtx.moe import _config_key
from tests.test_moe_compiler_execution import cuda, _example, _public, _result, _check
from tests.test_moe_saved_product import _config


@pytest.mark.parametrize("state", ["mxfp8", "gate_up_bf16", "gate_up_mxfp8"])
@pytest.mark.parametrize("save", [False, True])
def test_storage_contract(state, save):
    shape = (189, 128, 4, 95, 2, 64)
    layer = rtx.BalancedMoE(128, 4, 64, top_k=2, shared_hidden_features=128,
                            backward_state=state, save_expert_output=save)
    assert layer.shared_backward_state == "mxfp8"
    config = layer.config
    assert rtx.MXFP8MoEConfig.from_dict(config.to_dict()) == config
    assert ("save_expert_output" in config.to_dict()) == save
    adapter = make_moe_adapter(shape, None, initial=config)
    assert adapter.rejection(config) is None
    assert adapter.rejection(replace(config, save_expert_output=not save))
    assert make_moe_adapter(shape, None, initial=config, phase='forward').initial_config.training_state == 'recompute'
    automatic = make_moe_adapter(shape, None, tags={'saved_expert_trial': 'mx_and_blas'})
    assert bool(automatic.rejection(config)) == (save or state != 'mxfp8')
    key = _config_key(config)
    _, _, _, views, outputs = layout(shape, key, 'product_forward')
    assert all(views[i][2] < 0 for i in outputs)
    size = sum(math.prod(views[i][0]) * views[i][1].itemsize for i in outputs[1:])
    rows = 4 * config.prepared.physical_capacity(95)
    assert size == rows * (66 + {'mxfp8': 0, 'gate_up_mxfp8': 132, 'gate_up_bf16': 256}[state] + 256 * save)
    b = plan(layout(shape, key, 'product_backward')[0])[0]
    names = [step[1] for step in b.steps]
    assert names.count('compile_derivative') == int(state != 'mxfp8')
    assert names.count('compile_expert_packed_gemm') == 4 + int(not save) + int(state == 'mxfp8')
    if state != 'mxfp8':
        assert 'compile_expert_reblock' not in names
        assert 'compile_saved_derivative' not in names
    if save:
        assert all(-3 not in args[1] or all(spec[2] == 'transpose'
                   for ref, spec in zip(args[1], params[1]) if ref == -3)
                   for _, name, params, args in b.steps if name == 'compile_expert_quant')


def test_invalid_policy_and_shared_override():
    for kwargs in (dict(save_expert_output=True), dict(shared_backward_state="other"),
                   dict(backend="torch", shared_backward_state="bf16"),
                   dict(backward_state="gate_up_bf16", save_expert_output=1)):
        with pytest.raises(ValueError):
            rtx.BalancedMoE(128, 4, 64, top_k=2, shared_hidden_features=128, **kwargs)
    m = rtx.BalancedMoE(128, 4, 64, top_k=2, shared_hidden_features=128, backward_state='gate_up_mxfp8',
                        shared_backward_state='recompute')
    assert m.shared_backward_state == 'recompute' and m.config.gate_up_state == 'mxfp8'


@cuda
@pytest.mark.parametrize('state', ['gate_up_bf16', 'gate_up_mxfp8', 'saved_product'])
@pytest.mark.parametrize('kind,save,n,h', [('separate', True, 63, 64), ('reuse', False, 192, 128),
                                         ('reuse', True, 189, 64)])
def test_saved_expert_recipe(state, kind, save, n, h):
    operands, dy = _example((n, 128, 4, 2, h))
    with torch.no_grad():
        operands[4][0, 0] = 0
        operands[4][1, 1] = 1e-9
    shape = (n, 128, 4, operands[3].size(1), 2, h)
    base = _config(shape, kind)
    cfg = replace(base, training_state=state, save_expert_output=save,
                  prepared=replace(base.prepared, capacity_multiple=32))
    fn = _public(cfg)
    y = fn(*operands)
    assert all(t.untyped_storage().nbytes() == t.nbytes for t in y.grad_fn.saved_tensors[6:])
    expected = operational_reference(*operands, dy, gate_up_state=cfg.gate_up_state)
    actual = _result(fn, operands, dy)
    _check(actual, expected)
    ref = _result(_public(replace(cfg, training_state='recompute', save_expert_output=False)), operands, dy)
    assert torch.equal(actual[0], ref[0])
    for i in (3, 4):
        torch.testing.assert_close(actual[i], ref[i], rtol=1e-4, atol=2e-6)
    if n == 189:
        _check(_result(torch.compile(fn, fullgraph=True, dynamic=False), operands, dy), expected)
    vjp = torch.autograd.grad(y, (operands[0], operands[1], operands[2], operands[4]), dy)
    _check((y, *vjp), expected)


@cuda
@pytest.mark.parametrize('state,shared,save', [('gate_up_mxfp8', 'bf16', True),
                                              ('gate_up_bf16', 'recompute', False)])
def test_bound_layer_changed_pack(tmp_path, state, shared, save):
    from rtx._moe_selection import bound_config
    from tests.test_moe_frontend import _close
    from rtx._routing_varlen import workspace_bounds
    from rtx.moe import _packed_expert_spec, _parse
    policy = rtx.AutotunePolicy.preset("quick", max_trials=2, max_seconds=90, allow_bf16_dw=False,
                                       samples=3, warmup=1, confirmation_repeats=0)
    torch.manual_seed(776)
    with torch.cuda.stream(torch.cuda.Stream()):
        model = rtx.BalancedMoE(128, 4, 64, top_k=2, shared_hidden_features=128, device='cuda',
                                backward_state=state, shared_backward_state=shared, save_expert_output=save,
                                tuning_policy=policy, autotune_cache_dir=tmp_path)
        with torch.no_grad():
            model.router.projection_weight.normal_(0, .01)
        x = torch.randn(192, 128, device='cuda', dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn_like(x)
        cu = torch.tensor([0, 63, 128, 192], device='cuda', dtype=torch.int32)
        leaves = (x, *model.parameters())

        def step(fn):
            y = fn(x, cu_seqlens=cu)
            return y, *torch.autograd.grad(y, leaves, dy)

        cold = step(model)
        shape = (192, 128, 4, workspace_bounds(192, 3, 4, 2)[1], 2, 64)
        winner = _parse(bound_config(shape, str(x.device), _packed_expert_spec(model._expert_spec, 3), True))
        assert (winner.training_state, winner.save_expert_output) == (state, save)
        compiled = torch.compile(model, fullgraph=True, dynamic=False, options={'triton.cudagraphs': False})
        for _ in range(3):
            _close(step(compiled), cold)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            captured = step(compiled)
        with torch.no_grad():
            x.normal_()
            cu[1] = 32
        graph.replay()
        _close(captured, step(model))
        torch.testing.assert_close(captured, step(compiled))
        torch.cuda.synchronize()


@cuda
@pytest.mark.parametrize("fused", [False,True])
def test_saved_gate_up_indexed_weight_gradient(fused):
    shape = (512, 128, 4, 256, 2, 128)
    cfg = rtx.MXFP8MoEConfig(training_state='gate_up_mxfp8',
                              save_expert_output=fused, fuse_saved_route=fused)
    adapter = make_moe_adapter(shape, None, initial=cfg)
    cfg = adapter.update_fn(cfg, 'prepared.input_preparation', 'indexed_transpose')
    cfg = adapter.update_fn(cfg, 'prepared.gate_dw_engine', 'indexed')
    assert adapter.rejection(cfg) is None
    operands, dy = _example((512, 128, 4, 2, 128))
    _check(_result(_public(cfg), operands, dy),
           operational_reference(*operands, dy, gate_up_state='mxfp8'))


def test_saved_route_fusion_contract():
    base = rtx.MXFP8MoEConfig()
    assert "fuse_saved_route" not in base.to_dict()
    with pytest.raises(ValueError, match="fuse_saved_route"):
        replace(base, fuse_saved_route=True)
    model = rtx.BalancedMoE(128,4,64,top_k=2,shared_hidden_features=64,
                            backward_state="gate_up_bf16", save_expert_output=True)
    shape = (189,128,4,95,2,64)
    adapter = make_moe_adapter(shape,None,initial=model.config)
    assert adapter.axes["fuse_saved_route"] == (False, True)
    fused = adapter.update_fn(model.config, "fuse_saved_route", True)
    assert adapter.rejection(fused) is None
    assert rtx.MXFP8MoEConfig.from_dict(fused.to_dict()) == fused
    assert adapter.config_id(fused) != adapter.config_id(model.config)
    assert not make_moe_adapter(shape,None,initial=fused,phase="forward").initial_config.fuse_saved_route
    b = plan(layout(shape,_config_key(fused),"product_backward")[0])[0]
    assert any(name=="compile_route_gradient_reduce" for _,name,_,_ in b.steps)
    assert all(name!="compile_movement" or params[6]!="route_grad" for _,name,params,_ in b.steps)


@cuda
@pytest.mark.parametrize("state", ["gate_up_bf16", "gate_up_mxfp8"])
def test_saved_route_fusion_gradients(state):
    operands, dy = _example((189,128,4,2,64))
    cfg = rtx.BalancedMoE(128,4,64,top_k=2,shared_hidden_features=64,
                          backward_state=state,save_expert_output=True).config
    with torch.no_grad():
        operands[4][0,0] = 0
    actual = _result(_public(replace(cfg,fuse_saved_route=True)),operands,dy)
    ref = _result(_public(cfg),operands,dy)
    torch.testing.assert_close(actual[:-1],ref[:-1],rtol=0,atol=0)
    torch.testing.assert_close(actual[-1],ref[-1],rtol=1e-4,atol=2e-6)
    _check(actual,operational_reference(*operands,dy,gate_up_state=cfg.gate_up_state))
