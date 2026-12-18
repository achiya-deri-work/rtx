"""Combined BF16 QKV projection and local dK/dV scheduling."""
from dataclasses import replace

import pytest
import torch
import rtx
from rtx._qk_mxfp8_schedule import PANELS, PLANS, candidates
from rtx.self_attention import _run
from tests.test_mxfp8_self_attention import _case, _check, cuda

LOCAL = next(i for i, plan in enumerate(PLANS) if plan.local_dkv)
COMBINED = next(i for i, plan in enumerate(PLANS) if plan.combined)


@pytest.fixture(scope="module", autouse=True)
def isolate_projection_specializations():
    # The other attention suites specialize this same code object for
    # different architectures. Keep their Dynamo cache budgets independent.
    code = rtx.MXFP8SelfAttention.forward.__code__
    torch._dynamo.reset_code(code)
    yield
    torch._dynamo.reset_code(code)


def test_admission():
    for bound, d, causal, backward, local in [
        (4096, 64, False, True, True), (8192, 64, False, True, True),
        (2048, 64, False, True, True), (2047, 64, False, True, False), (4096, 128, False, True, False),
        (4096, 64, True, True, False), (4096, 64, False, False, False),
    ]:
        args = (bound * 2, 2, bound, d, 8, causal, backward)
        plans = candidates(*args, combined=True)
        assert plans[0] == 0 and COMBINED in plans[:4]
        assert (LOCAL in plans) == local
        assert COMBINED not in candidates(*args)
    with pytest.raises(ValueError, match="qkv_projection"):
        rtx.MXFP8AttentionConfig(qkv_projection="invalid")


def test_long_backward_composes_only_eligible_options():
    args = (8191, 4, 2048, 64, 8, False, True)
    budget = 8192 * 8 * 64 * 2
    for combined in (False, True):
        for native in (False, True):
            for limit in (budget - 1, budget):
                plans = candidates(*args, limit, combined=combined, native_dw=native)
                extra = [PLANS[i] for i in plans if PLANS[i].local_dkv and i != LOCAL]
                restore = native and limit == budget
                assert len(extra) == int(combined or restore)
                if extra:
                    assert extra[0] == PLANS[plans[1]]
                    assert (extra[0].combined, extra[0].restore_o) == (combined, restore)
    for args in [(8192, 4, 2048, 64, 8, True, True), (8192, 4, 2048, 64, 8, False, False),
                 (8192, 4, 2048, 128, 8, False, True)]:
        assert not any(PLANS[i].local_dkv for i in candidates(*args, 2 * budget, combined=True, native_dw=True))


@cuda
@pytest.mark.parametrize("hk,d,causal", [(8,64,False), (8,128,True), (2,64,True), (2,128,False)])
def test_combined_matches_separate_and_does_not_pin_qkv(hk, d, causal):
    layer, x, kw = _case(hk, d, causal)
    before = tuple(id(p) for p in layer.parameters())
    leaves = (x, *layer.parameters())
    dy = torch.randn_like(x)
    def run():
        y = layer(x, **kw)
        return y, *torch.autograd.grad(y, leaves, dy)
    reference = run()
    layer.config = replace(layer.config, qkv_projection="combined")
    sizes = []
    def save(value):
        sizes.append(value.untyped_storage().nbytes())
        return value.detach()
    with torch.autograd.graph.saved_tensors_hooks(save, lambda t: t):
        actual = run()
    assert x.size(0) * (8 + 2*hk) * d * 2 not in sizes
    _check(actual, reference, .005)
    assert torch.equal(actual[0], reference[0])
    assert before == tuple(id(p) for p in layer.parameters())
    assert all(p.grad is None for p in layer.parameters())
    with torch.no_grad():
        assert torch.equal(layer(x, **kw), reference[0])


@cuda
def test_combined_rejects_incompatible_saved_states_and_tables():
    layer, x, kw = _case()
    layer.config = replace(layer.config, qkv_projection="combined", backward_state="input")
    with pytest.raises(ValueError, match="combined QKV"):
        layer(x, **kw)
    layer.config = replace(layer.config, backward_state="output")
    kw["sin"].requires_grad_()
    with pytest.raises(ValueError, match="combined QKV"):
        layer(x, **kw)


@cuda
@pytest.mark.parametrize("hk,batch,bound", [(8,1,4096), (8,2,4096), (2,3,2113), (2,4,2049)])
def test_local_dkv_uniform_and_loose(hk, batch, bound):
    layer, _, _ = _case(hk)
    lengths = [bound] * batch if batch <= 2 else [0, 33, bound - 3] + [65] * (batch - 3)
    cu = torch.tensor([0,*lengths], device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
    x = torch.randn(sum(lengths), 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    pos = torch.randn(len(x), 32, device="cuda")
    args = layer._arguments(x, pos.sin(), pos.cos(), cu, bound)
    dy = torch.randn_like(x)
    def run(plan):
        y = _run(*args, PANELS, plan)
        return y, *torch.autograd.grad(y, (x, *layer.parameters()), dy)
    _check(run(LOCAL), run(0), .005)
    layer.config = replace(layer.config, output_storage="mxfp8")
    args = layer._arguments(x, pos.sin(), pos.cos(), cu, bound)
    by_name = {p.name: i for i, p in enumerate(PLANS)}
    for trial, baseline in (("combined_local_dkv", "combined_qkv"),
                            ("restore_local_dkv", "restore_o"),
                            ("combined_restore_local_dkv", "combined_restore_o")):
        _check(run(by_name[trial]), run(by_name[baseline]), .005)


@cuda
@pytest.mark.parametrize("plan", [COMBINED, LOCAL])
def test_fullgraph_replay_new_offsets(plan):
    with torch.cuda.stream(torch.cuda.Stream()):
        layer, x, kw = _case(2, 64, plan == COMBINED)
        kw["max_seqlen"] = 2304
        dy = torch.randn_like(x)
        def forward(x):
            return _run(*layer._arguments(x, **kw), PANELS, plan)
        # Match execution modes. Inductor can change the BF16 dX addition
        # order even for the default three separate projections.
        def default(x):
            return layer(x, **kw)
        reference = torch.compile(default, fullgraph=True, dynamic=False)
        compiled = torch.compile(forward, fullgraph=True, dynamic=False)
        def step(fn):
            y = fn(x)
            return y, *torch.autograd.grad(y, (x, *layer.parameters()), dy)
        step(reference)
        for _ in range(3):
            step(compiled)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            actual = step(compiled)
        for offsets in ([0,0,31,128,256], [0,127,128,129,256]):
            kw["cu_seqlens"].copy_(torch.tensor(offsets, device="cuda", dtype=torch.int32))
            with torch.no_grad():
                x.normal_()
                dy.normal_()
            graph.replay()
            _check(actual, step(reference), .005)


@cuda
def test_qkv_backward_dispatch():
    from rtx._qk_mxfp8_encoder import _group_backward

    layer, x, kw = _case(2)
    layer.config = replace(layer.config, qkv_projection="combined")
    y = layer(x, **kw)
    # Exercise the actual packed payloads, statistics and output weight.
    args = (torch.randn_like(y), *(t.detach() for t in y.grad_fn.saved_tensors), kw["max_seqlen"], False, 0)
    torch.library.opcheck(_group_backward, args)


@cuda
@pytest.mark.parametrize("hk,d,causal,plan", [
    (8, 64, False, LOCAL), (8, 128, True, 0), (2, 64, True, 9), (2, 128, False, 0),
])
def test_direct_value_gradient_on_tails(hk, d, causal, plan):
    layer, _, kw = _case(hk, d, causal)
    # The last physical tile is incomplete. Include a zero-length sequence.
    x = torch.randn(195, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    kw.update(cu_seqlens=torch.tensor([0, 0, 1, 66, 195], dtype=torch.int32, device="cuda"),
              max_seqlen=2304 if plan == LOCAL else 129, sin=kw["sin"][:195], cos=kw["cos"][:195])
    dy = torch.randn((512, 195), device="cuda", dtype=x.dtype).T

    def run(mode):
        layer.config = replace(layer.config, qkv_projection=mode)
        y = _run(*layer._arguments(x, **kw), PANELS, plan)
        return y, *torch.autograd.grad(y, (x, *layer.parameters()), dy)

    _check(run("combined"), run("separate"))


@cuda
@pytest.mark.parametrize("projection", ["separate", "combined"])
@pytest.mark.parametrize("kind", [torch.nn.LayerNorm, torch.nn.RMSNorm])
def test_checkpoint_normalization_storage_gradients_and_reentrancy(projection, kind):
    layer, x, kw = _case(2, 64, True)
    layer.config = replace(layer.config, qkv_projection=projection)
    norm = kind(512, device="cuda", dtype=torch.bfloat16)
    leaves = (x, *layer.parameters(), *norm.parameters())
    dy = torch.randn_like(x)
    keys = tuple(layer.state_dict())
    saved = set()

    def pack(tensor):
        if tensor.shape == x.shape:
            saved.add(tensor.untyped_storage().data_ptr())
        return tensor.detach()

    expected = layer(norm(x), **kw)
    grads = torch.autograd.grad(expected, leaves, dy)
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        y = layer(x, checkpoint_norm=norm, **kw)
    assert saved == {x.untyped_storage().data_ptr()}
    # Another live forward and an abandoned forward cannot replace saved state.
    z = layer(-x, checkpoint_norm=norm, **kw)
    layer(x.detach(), checkpoint_norm=norm, **kw)
    assert torch.equal(y, expected)
    _check(torch.autograd.grad(y, leaves, dy), grads)
    _check(torch.autograd.grad(z, leaves, dy), torch.autograd.grad(layer(norm(-x), **kw), leaves, dy))
    assert tuple(layer.state_dict()) == keys
    with torch.no_grad():
        assert torch.equal(layer(x, checkpoint_norm=norm, **kw), expected)


@cuda
def test_checkpoint_norm_validation():
    layer, x, kw = _case()
    with pytest.raises(TypeError, match="checkpoint_norm"):
        layer(x, checkpoint_norm=torch.nn.Dropout(), **kw)
    with pytest.raises(ValueError, match="embedding"):
        layer(x, checkpoint_norm=torch.nn.LayerNorm(256), **kw)
    with pytest.raises(ValueError, match="device"):
        layer(x, checkpoint_norm=torch.nn.LayerNorm(512), **kw)


@cuda
def test_checkpoint_norm_tuning_and_replay(tmp_path):
    options = dict(autotune_cache_dir=tmp_path,
                   tuning_policy=rtx.AutotunePolicy.preset("quick", max_trials=3, calls_per_sample=1))
    with torch.cuda.stream(torch.cuda.Stream()):
        layer, x, kw = _case(8, autotune="balanced", **options)
        norm = torch.nn.LayerNorm(512, device="cuda", dtype=torch.bfloat16)
        norm.weight.grad = torch.ones_like(norm.weight)
        kw["checkpoint_norm"] = norm
        layer.autotune_(x, **kw)
        assert torch.all(norm.weight.grad == 1) and norm.bias.grad is None
        cached, _, _ = _case(8, autotune="cache", **options)
        cached.load_state_dict(layer.state_dict())
        cached.autotune_(x, **kw)
        assert cached._plans == layer._plans
        cached.autotune_(x, **{k: v for k, v in kw.items() if k != "checkpoint_norm"})
        assert len(cached._plans) == 2
        compiled = torch.compile(layer, fullgraph=True, dynamic=False)
        dy = torch.randn_like(x)

        def step():
            y = compiled(x, **kw)
            return y, *torch.autograd.grad(y, (x, *layer.parameters(), *norm.parameters()), dy)

        for _ in range(3):
            step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            captured = step()
        with torch.no_grad():
            norm.weight.add_(.02)
            x.normal_()
            kw["cu_seqlens"].copy_(torch.tensor([0, 128, 128, 161, 256], device="cuda", dtype=torch.int32))
        graph.replay()
        _check(captured, step())


@cuda
@pytest.mark.parametrize("norm_cls,affine", [(torch.nn.RMSNorm, True), (torch.nn.LayerNorm, False)])
def test_compiled_checkpoint_optimizer_step(norm_cls, affine):
    layer, x, kw = _case(2, 128, False)
    layer.config = replace(layer.config, qkv_projection="combined")
    norm = norm_cls(512, elementwise_affine=affine, device="cuda", dtype=torch.float32)
    compiled = torch.compile(layer, fullgraph=True, dynamic=False)
    params = (*layer.parameters(), *norm.parameters())
    opt = torch.optim.AdamW(params, lr=.001, fused=True)
    x = x.detach()
    dy = torch.randn_like(x)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        y = compiled(x, checkpoint_norm=norm, **kw)
        y.backward(dy)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
        opt.step()
    with torch.no_grad():
        assert torch.equal(layer(x, checkpoint_norm=norm, **kw), layer(norm(x).bfloat16(), **kw))


@cuda
@pytest.mark.parametrize("hk,causal", [(8, False), (2, True)])
def test_combined_graph_reuses_slots_and_private_key_storage(hk, causal, monkeypatch):
    from rtx import _qk_mxfp8_attention as attention
    from rtx.autotune.attention_plans import _capture

    layer, x, kw = _case(hk, 64, causal)
    layer.config = replace(layer.config, qkv_projection="combined", output_storage="mxfp8")
    leaves = (x, *layer.parameters())
    dy = torch.randn_like(x)
    storage = []
    launch = attention._launch_packed_backward

    def observe(*args, **options):
        dq, dk, dqkv = launch(*args, **options)
        if options.get("direct_dv"):
            storage.append((dk is None, dq.dtype, tuple(dqkv.shape)))
        return dq, dk, dqkv

    monkeypatch.setattr(attention, "_launch_packed_backward", observe)

    def step(offsets):
        y = layer(x, **dict(kw, cu_seqlens=offsets))
        return y.detach(), *torch.autograd.grad(y, leaves, dy)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        cu = kw["cu_seqlens"]
        graph, result = _capture(step, cu, 1)
        try:
            for row in ([0, 128, 256], [0, 63, 128, 256], [0, 0, 31, 128, 256], [0, 128, 256]):
                exact = cu[:len(row)]
                exact.copy_(torch.tensor(row, dtype=torch.int32, device=x.device))
                cu[len(row):].fill_(len(x))
                graph.replay()
                ref = step(exact)
                assert torch.equal(result[0], ref[0])
                _check(result, ref)
        finally:
            stream.synchronize()
            graph.reset()
    torch.cuda.current_stream().wait_stream(stream)
    assert set(storage) == {(True, torch.float32, (256, 8 + 2 * hk, 64))}
