"""Model ownership, both operand orientations, and FP32 optimizer checkpoints."""

import copy

import pytest
import torch
from torch import nn

import rtx
from rtx.optim import AdamW, Muon, _orthogonalize

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0), reason="SM120"
)
cuda = {"device": "cuda", "dtype": torch.bfloat16}


def test_binding_rejects_iterators_and_preserves_unbound_weights():
    m = rtx.MXFP8Linear(128, 128, device="cpu", dtype=torch.bfloat16)
    before = m.weight.detach().clone()
    with pytest.raises(TypeError, match="model"):
        AdamW(m.parameters())
    with pytest.raises(ValueError, match="CUDA"):
        AdamW(m)
    assert not hasattr(m, "_rtx_owned")
    torch.testing.assert_close(m.weight, before)


@pytest.mark.parametrize("shape", [(2, 16, 32), (2, 64, 16)])
def test_muon_logical_gate_and_expert_boundaries(shape):
    from torch.optim._muon import _zeropower_via_newtonschulz

    g = torch.randn(shape)
    reference = torch.stack(
        [
            _zeropower_via_newtonschulz(t, (3.4445, -4.775, 2.0315), 5, 1e-7)
            for t in g.view(4, shape[1] // 2, -1)
        ]
    )
    actual = _orthogonalize(g, True, 5)
    torch.testing.assert_close(actual, reference.view_as(g), atol=0.01, rtol=0.01)


def _model(kind):
    if kind in ("direct", "rht16", "eden"):
        from rtx.experimental_eden_layers import EdenProjection, EdenSiTU

        def w(rows):
            return nn.Parameter(torch.randn(rows, 512, **cuda) * 0.03)

        return (
            EdenSiTU(w(1024), w(512)) if kind == "eden" else EdenProjection(w(512), gradient_policy=kind)
        )
    return getattr(rtx, kind)(512, 512, **cuda, autotune="off")


@gpu
@pytest.mark.parametrize(
    "kind", ["MXFP8Linear", "NVFP4Linear", "MXFP8MLP", "NVFP4MLP", "direct", "rht16", "eden"]
)
def test_outputs_gradients_refresh_and_checkpoint(kind):
    torch.manual_seed(123)
    model = _model(kind)
    reference = _model(kind)
    reference.load_state_dict(model.state_dict())
    opt = AdamW(model, autotune="off")
    leaves = list(model.parameters())
    assert all(p.untyped_storage().nbytes() == 2 and p.stride(-1) == 0 for p in leaves)
    original = [u.data[0].clone().view(torch.uint8) for u in opt._units]
    addresses = [[v.data_ptr() for v in u.data] for u in opt._units]
    x = torch.randn(1024, 512, requires_grad=True, **cuda)
    other = x.detach().requires_grad_()
    dy = torch.randn_like(x)
    rng = torch.cuda.get_rng_state()
    y = model(x)
    y.backward(dy)
    torch.cuda.set_rng_state(rng)
    if kind == "direct":
        from rtx.experimental_direct_projection import direct_projection

        z = direct_projection(other, reference.weight, prepack=True)
    else:
        z = reference(other)
    z.backward(dy)
    torch.testing.assert_close(y, z, rtol=0, atol=0)
    for p, q in zip([x, *leaves], [other, *reference.parameters()], strict=True):
        torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
    assert all(p.grad.isfinite().all() for p in [x, *leaves])
    master = nn.Parameter(opt.state[leaves[0]]["master"].clone())
    ctrl = torch.optim.AdamW([master], lr=0.0003, betas=(0.9, 0.95))
    for i in range(3):
        if i == 1:
            opt.capture_step_()
        master.grad = leaves[0].grad.float()
        ctrl.step()
        opt.step()
        torch.testing.assert_close(opt.state[leaves[0]]["master"], master, rtol=0, atol=2e-7)
    assert addresses == [[v.data_ptr() for v in u.data] for u in opt._units]
    for u, before in zip(opt._units, original, strict=True):
        assert not torch.equal(u.data[0].view(torch.uint8), before)
    new = _model(kind)
    new.load_state_dict(model.state_dict())
    resumed = AdamW(new, autotune="off")
    resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
    for a, b in zip(opt._units, resumed._units, strict=True):
        for v, w in zip(a.data, b.data, strict=True):
            assert torch.equal(v.view(torch.uint8), w.view(torch.uint8))
    for p, q in zip(leaves, new.parameters(), strict=True):
        for k in ("master", "exp_avg", "exp_avg_sq"):
            assert opt.state[p][k].dtype == torch.float32
            assert torch.equal(opt.state[p][k], resumed.state[q][k])


@gpu
@pytest.mark.parametrize("cross", [False, True])
@pytest.mark.parametrize("exclude", [False, True])
def test_attention_exclusion_and_compile(cross, exclude):
    from rtx.self_attention import MXFP8Attention

    m = MXFP8Attention(512, **cuda)
    v = m.v_proj.weight
    opt = Muon(m, exclude="v_proj" if exclude else (), autotune="off")
    members = {name for info in opt.packed_weights().values() for name in info["weights"]}
    expected = {"q_proj.weight", "k_proj.weight", "out_proj.weight"}
    assert members == (expected if exclude else expected | {"v_proj.weight"})
    assert m.v_proj.weight is v and v.is_contiguous() == exclude
    assert torch.count_nonzero(m.q_proj(torch.randn(512, 512, **cuda))) > 0
    x = torch.randn(1024, 512, requires_grad=True, **cuda)
    cu = torch.tensor([0, 512, 1024], device="cuda", dtype=torch.int32)
    phase = torch.randn(1024, 32, device="cuda")
    kw = {"cu_seqlens": cu, "max_seqlen": 512, "sin": phase.sin(), "cos": phase.cos()}
    if cross:
        kw.update(
            memory=x[:512],
            cu_seqlens_k=cu // 2,
            max_seqlen_k=256,
            sin_k=phase[:512].sin(),
            cos_k=phase[:512].cos(),
        )
    run = torch.compile(m, fullgraph=True)
    for _ in range(2):
        opt.zero_grad()
        run(x, **kw).backward(torch.randn_like(x))
        assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
        opt.step()


@gpu
@pytest.mark.parametrize(
    "backend,more",
    [
        ("mxfp8", {}),
        ("nvfp4", {}),
        ("nvfp4", {"nvfp4_gate_scale": "four_over_six"}),
        ("nvfp4_situ_eden", {}),
        (
            "nvfp4_situ_eden",
            {"situ_route_gradient": "hidden", "situ_rotation_size": 16, "situ_square_weights": True},
        ),
    ],
)
def test_banks_and_accumulation(backend, more):
    def build():
        return rtx.BalancedMoE(
            512,
            8,
            128,
            top_k=4,
            shared_hidden_features=512,
            backend=backend,
            autotune="off",
            **more,
            **cuda,
        )

    model = build()
    before = copy.deepcopy(model.state_dict())
    opt = Muon(model, autotune="off")
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert model.gate_up.weight.untyped_storage().nbytes() == 2
    x = torch.randn(1024, 512, requires_grad=True, **cuda)
    for _ in range(2):
        model(x).backward(torch.randn_like(x))
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    opt.step()
    new = build()
    new.load_state_dict(model.state_dict())
    assert not torch.equal(
        new.state_dict()["gate_up.projections.e0_gate.weight"],
        before["gate_up.projections.e0_gate.weight"],
    )
    restored = Muon(new, autotune="off")
    restored.load_state_dict(opt.state_dict())
    torch.testing.assert_close(model(x), new(x), atol=0, rtol=0)


@gpu
def test_tune_replay_and_stale_graph(tmp_path):
    model = _model("direct")
    opt = AdamW(model, autotune="quick", autotune_cache_dir=tmp_path)
    x = torch.randn(1024, 512, requires_grad=True, **cuda)
    rng = torch.cuda.get_rng_state()
    model(x)
    assert torch.equal(rng, torch.cuda.get_rng_state())
    assert all(p.grad is None for p in model.parameters())
    assert opt.tuning_results["weight"]["training"]
    second = _model("direct")
    reuse = AdamW(second, autotune="cache", autotune_cache_dir=tmp_path)
    second(x)
    assert reuse.tuning_results["weight"]["training"]
    y = model(x)
    model(x).backward(torch.randn_like(x))
    opt.step()
    with pytest.raises(RuntimeError, match="modified"):
        y.backward(torch.randn_like(x))


@gpu
def test_mlp_cache_and_compiled_update(tmp_path):
    x = torch.randn(1024, 512, **cuda, requires_grad=True)
    model = _model("MXFP8MLP")
    opt = AdamW(model, autotune="quick", autotune_cache_dir=tmp_path)
    opt.autotune_(lambda: model(x))
    fresh = _model("MXFP8MLP")
    fresh.load_state_dict(model.state_dict())
    cache = AdamW(fresh, autotune="cache", autotune_cache_dir=tmp_path)
    cache.autotune_(lambda: fresh(x))
    for optimizer in (opt, cache):
        trials = optimizer.tuning_results["gate_up_weight"]["training"]
        assert "(1024, True)" in trials
    compiled = torch.compile(fresh, fullgraph=True)
    for _ in range(2):
        cache.zero_grad()
        compiled(x).backward(torch.randn_like(x))
        assert all(p.grad.isfinite().all() for p in fresh.parameters())
        cache.step()


@gpu
def test_explicit_warmup_and_excluded_weight(tmp_path):
    m = nn.Sequential(_model("MXFP8Linear"), _model("NVFP4Linear"))
    ordinary = m[0].weight
    opt = AdamW(m, autotune="quick", exclude=("0",), autotune_cache_dir=tmp_path)
    x = torch.randn(1024, 512, **cuda, requires_grad=True)
    rng = torch.cuda.get_rng_state()
    opt.autotune_(lambda: m(x))
    assert torch.equal(torch.cuda.get_rng_state(), rng)
    assert all(p.grad is None for p in m.parameters())
    assert m[0].weight is ordinary and ordinary.is_contiguous()
    assert opt.tuning_results["1.weight"]["training"]
    assert opt.tuning_results["1.weight"]["writer"]["median_us"]
    torch.compile(m, fullgraph=True)(x).backward(torch.randn_like(x))
    opt.step()
    restored = copy.deepcopy(opt.state_dict())
    restored["state"][0]["master"] = restored["state"][0]["master"].bfloat16()
    with pytest.raises(ValueError, match="Invalid master"):
        opt.load_state_dict(restored)


@gpu
@pytest.mark.parametrize("method", ["mxfp8", "nvfp4", "nvfp4_situ_eden"])
def test_constrained(method):
    from rtx.constrained import ConstrainedMoE

    m = ConstrainedMoE(512, 8, 128, shared_hidden_features=512, backend=method, **cuda)
    opt = AdamW(m, autotune="off")
    x = torch.randn(1024, 512, **cuda, requires_grad=True)
    m(x).backward(torch.randn_like(x))
    opt.step()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())


@gpu
@pytest.mark.parametrize("opt_class", [AdamW, Muon])
def test_mixed_model_captured_updates(opt_class):
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.pre = _model("MXFP8Linear")
            self.attention = rtx.MXFP8Attention(512, **cuda)
            self.dense = _model("NVFP4MLP")
            self.moe = rtx.BalancedMoE(
                512, 8, 128, top_k=4, shared_hidden_features=512, backend="nvfp4", autotune="off", **cuda
            )
            self.post = _model("NVFP4Linear")
            self.tail = nn.Sequential(_model("MXFP8Linear"))

        def forward(self, x, cu, phase):
            x = self.pre(x)
            x = x + self.attention(x, cu_seqlens=cu, max_seqlen=512, sin=phase.sin(), cos=phase.cos())
            return self.tail(self.post(x + self.dense(x) + self.moe(x)))

    torch.manual_seed(124)
    model = Block()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    opt = opt_class(model, exclude="tail", autotune="off")
    members = {name for info in opt.packed_weights().values() for name in info["weights"]}
    assert len(members) == 12
    assert "tail.0.weight" not in members and model.tail[0].weight.is_contiguous()
    run = torch.compile(model, fullgraph=True)
    cu = torch.tensor([0, 512, 1024], device="cuda", dtype=torch.int32)
    phase = torch.randn(1024, 32, device="cuda")
    x = torch.randn(1024, 512, requires_grad=True, **cuda)
    for i in range(3):
        opt.zero_grad(set_to_none=False)
        y = run(x, cu, phase)
        y.backward(torch.randn_like(y))
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
        opt.step()
        if i == 0:
            opt.capture_step_()
    opt.release_graph_()
    after = model.state_dict()
    assert after.keys() == before.keys()
    for name in (
        "pre.weight",
        "attention.v_proj.weight",
        "dense.down_weight",
        "moe.gate_up.projections.e0_up.weight",
        "moe.shared_down.0.weight",
        "post.weight",
        "tail.0.weight",
    ):
        assert not torch.equal(after[name], before[name]), name


def test_search_effort_and_confirmation():
    from rtx.autotune.effort import AutotunePolicy
    from rtx.optim._tuning import _close_times, _valid_record

    policy = AutotunePolicy.preset("balanced")
    record = {"winner": 0, "median_us": {"0": 12.0}, "budget": 8}
    assert _valid_record(record, "cache", None, 16)
    assert _valid_record(record, "balanced", policy, 8)
    assert not _valid_record(record, "balanced", policy, 16)
    for broken in (None, {}, dict(record, winner=False), dict(record, winner=1)):
        assert not _valid_record(broken, "cache", None, 16)
    assert _close_times({1: 10.0, 2: 10.1, 3: 12.0}) == [1, 2]
    assert _close_times({1: 10.0, 2: 10.4}) == [1]
    assert len(_close_times(dict.fromkeys(range(10), 10.0))) == 3


@gpu
@pytest.mark.parametrize("width", [512, 768, 1024])
@pytest.mark.parametrize("hidden", [128, 256])
@pytest.mark.parametrize("tall", [True, False])
def test_symmetric_expert_muon(width, hidden, tall):
    from rtx.optim._gram import symmetric

    r, c = (width, hidden) if tall else (hidden, width)
    x = torch.randn(16, r, c, **cuda)
    x[0].zero_()
    expected = _orthogonalize(x, False, 5)
    master = torch.zeros_like(x, dtype=torch.float32)
    dst = torch.empty_like(x)
    symmetric(x, master, dst, torch.ones(2, device=x.device))
    assert torch.equal(expected, dst) and torch.equal(master, expected.float())


@gpu
@pytest.mark.parametrize("cls", [Muon, AdamW])
@pytest.mark.parametrize("hidden", [128, 256])
@pytest.mark.parametrize("saved_input", ["slot", "token"])
def test_delayed_publication(cls, hidden, saved_input):
    def build(state=None):
        m = rtx.BalancedMoE(
            512,
            8,
            hidden,
            top_k=4,
            num_shared_experts=0,
            shared_hidden_features=128,
            backend="nvfp4_situ_eden",
            situ_route_gradient="hidden",
            situ_rotation_size=16,
            situ_square_weights=hidden == 128,
            autotune="off",
            **cuda,
        )
        if state is not None:
            m.load_state_dict(state)
        # Save layout is ephemeral. The same checkpoint must load under
        # the original slot policy after a token-order training update.
        policy = saved_input if state is None else "slot"
        return m, cls(m, autotune="off").enable_delayed_experts_(saved_input=policy)

    torch.manual_seed(714)
    m, opt = build()
    with pytest.raises(RuntimeError, match="every bank"):
        opt.step()
    x = torch.randn(1024, 512, **cuda)
    m(x).backward(torch.randn_like(x))
    # Force a finite range miss on one bank and verify it is recovered.
    opt._delayed.writers[0][1].next.fill_(1.0e-10)
    opt.step()
    assert opt.expert_repairs == 1
    for _, bank in opt._delayed.writers:
        assert torch.equal(bank.next[0], bank.master.bfloat16().abs().amax().float())
        payload = bank.payload.clone()
        bank.encode(bank.master.bfloat16())
        assert torch.equal(payload, bank.payload)
    opt.capture_step_()
    opt.step()
    for _, bank in opt._delayed.writers:
        assert torch.equal(bank.next[0], bank.master.bfloat16().abs().amax().float())
    assert all(
        v.dtype == torch.float32 for st in opt.state.values() for v in st.values() if torch.is_tensor(v)
    )
    new, restored = build(m.state_dict())
    checkpoint = copy.deepcopy(opt.state_dict())
    restored.load_state_dict(checkpoint)
    assert torch.equal(opt._delayed.state_dict(), restored._delayed.state_dict())

    def compare():
        for (p, w), (q, v) in zip(opt._delayed.writers, restored._delayed.writers, strict=True):
            assert torch.equal(w.payload, v.payload)
            assert torch.equal(opt.state[p]["master"], restored.state[q]["master"])

    compare()
    for p, q in zip(m.parameters(), new.parameters(), strict=True):
        if p.grad is not None:
            q.grad = p.grad.clone()
    opt.step()
    restored.step()
    compare()
    assert torch.equal(m(x), new(x))
    checkpoint.pop("expert_scales")
    with pytest.raises(ValueError, match="scale policy"):
        restored.load_state_dict(checkpoint)


@gpu
def test_direct_join_and_capture(tmp_path):
    from rtx.experimental_direct_projection import direct_projection

    d = 512
    m = rtx.MXFP8Attention(d, num_heads=8, head_dim=64, autotune="off", **cuda)
    weights = [p.weight.detach().clone() for p in (m.q_proj, m.k_proj, m.v_proj)]
    opt = Muon(m, weight_storage="nvfp4", autotune="balanced", autotune_cache_dir=tmp_path)
    x = torch.randn(4096, d, requires_grad=True, **cuda)
    cu = torch.arange(0, len(x) + 1, 512, device=x.device, dtype=torch.int32)
    r = torch.randn(len(x), 32, device=x.device)

    def call():
        return m(x, cu_seqlens=cu, max_seqlen=512, sin=r.sin(), cos=r.cos())

    opt.autotune_(call)
    for p, w in zip((m.q_proj, m.k_proj, m.v_proj), weights, strict=True):
        assert torch.equal(p(x), direct_projection(x, w, prepack=True))
    y = call()
    y.backward(torch.randn_like(y))
    assert all(p.grad is not None and p.grad.isfinite().all() for p in opt._slots)
    opt.step()
    assert any(len(u.edges) == 3 for u in opt._units)


@gpu
@pytest.mark.parametrize("hidden", [128, 256])
def test_gram_search_cache_and_private_state(tmp_path, hidden):
    from rtx.autotune.effort import AutotunePolicy
    from rtx.optim._gram import tune
    from rtx.optim._tuning import Search

    m = rtx.BalancedMoE(
        512,
        8,
        hidden,
        top_k=4,
        num_shared_experts=0,
        shared_hidden_features=128,
        backend="mxfp8",
        autotune="off",
        **cuda,
    )
    opt = Muon(m, autotune="off")
    masters = {p: s.master.clone() for p, s in opt._slots.items()}
    x = torch.randn(1024, 512, **cuda)
    opt.autotune_(lambda: m(x), tune_gram=False)
    assert not opt.gram_results and not hasattr(opt, "_gram_plans")
    torch.manual_seed(1451)
    before = torch.cuda.get_rng_state()
    tune(opt, Search(("balanced", AutotunePolicy.preset("balanced"), tmp_path), {}))
    assert torch.equal(before, torch.cuda.get_rng_state())
    plans = opt._gram_plans
    assert len(plans) == 2
    tune(opt, Search(("cache", None, tmp_path), {}))
    assert plans == opt._gram_plans
    for p, s in opt._slots.items():
        assert torch.equal(s.master, masters[p]) and p.grad is None
        assert set(opt.state[p]) == {"master"}
    assert all(v["winner"] not in v["rejected"] for v in opt.gram_results.values())


@gpu
@pytest.mark.parametrize("experts,width", [(60, 768), (100, 1024)])
@pytest.mark.parametrize("muon", [True, False])
def test_h256_fused_update(experts, width, muon):
    """Compare both production bank shapes with an unfused update and fresh encoding."""
    from rtx.kernels.expert_adamw import ExpertAdamW
    from rtx.kernels.expert_muon import FullMomentum
    from rtx.kernels.mxfp8_saved import launch
    from rtx.optim._gram import symmetric
    from rtx.optim._publication import Group

    torch.manual_seed(711)
    entries = []
    for rows, cols in ((512, width), (width, 256)):
        master = torch.empty(experts, rows, cols, device="cuda").normal_(std=0.02)
        p = master.bfloat16()
        p.grad = torch.randn_like(p)
        entries.append((p, master))
    group = Group(entries, muon)
    lr = 0.0003
    clip = torch.tensor([0.375], device="cuda")
    rates = torch.tensor(
        [1 - lr * 0.01, -lr * 0.2 * width**0.5] if muon else [0.375, lr * 0.01, lr / 0.1, 0.05**0.5],
        device="cuda",
    )
    refs = []
    for p, bank in group.writers:
        w = bank.master.clone()
        m = torch.zeros_like(w)
        bank.m = torch.zeros_like(w)
        y = torch.empty_like(p)
        if muon:
            launch(FullMomentum(), p.numel(), 1, m, p.grad, clip, y)
            x = y.view(-1, 256, width) if bank.pack.gate else y
            symmetric(x, w, torch.empty_like(p), rates)
        else:
            v = torch.zeros_like(w)
            bank.v = torch.zeros_like(w)
            launch(ExpertAdamW(), p.numel(), 1, w, p.grad, m, v, y, rates)
        refs.append((w, m, None if muon else v))
    group.advance(clip, rates)
    assert not group.flags.any()
    for (_, bank), (w, m, v) in zip(group.writers, refs, strict=True):
        assert torch.equal(bank.master, w)
        assert torch.equal(bank.m, m)
        if v is not None:
            assert torch.equal(bank.v, v)
        assert torch.equal(bank.next[0], w.bfloat16().abs().amax().float())
        packed = bank.payload.clone()
        bank.encode(w.bfloat16())
        assert torch.equal(packed, bank.payload)


@gpu
@pytest.mark.parametrize("opt_class", [AdamW, Muon])
@pytest.mark.parametrize("storage", ["mxfp8", "nvfp4"])
def test_serial_training_update_pool_matches_private_graph(opt_class, storage):
    """The training graph may reuse update scratch, never persistent state."""
    torch.manual_seed(137)
    inputs = torch.randn(6, 2048, 512, **cuda)
    dys = torch.randn_like(inputs)
    original = _model("MXFP8Linear").state_dict()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def execute(shared):
        torch.manual_seed(193)
        layer = _model("MXFP8Linear")
        layer.load_state_dict(original)
        opt = opt_class(layer, weight_storage=storage, autotune="off")
        x, dy = inputs[0].clone(), dys[0].clone()

        def fb():
            opt.zero_grad(set_to_none=True)
            y = layer(x)
            y.backward(dy)
            return y

        fb()
        opt.zero_grad(set_to_none=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y = fb()
        outputs = []
        for i, (a, b) in enumerate(zip(inputs, dys, strict=True)):
            x.copy_(a)
            dy.copy_(b)
            graph.replay()
            opt.step(max_grad_norm=1.0)
            if i == 0:
                opt.capture_step_(pool=graph.pool() if shared else None)
                assert (opt._capture[0].pool() == graph.pool()) == shared
            outputs.append((y.detach().clone(), layer.weight.grad.clone(), opt.last_grad_norm.clone()))
        state = copy.deepcopy(opt.state_dict()["state"])
        packed = [v.view(torch.uint8).clone() for u in opt._units for v in u.data]
        return outputs, state, packed

    with torch.cuda.stream(stream):
        ref = execute(False)
        candidate = execute(True)
        torch.testing.assert_close(candidate, ref, rtol=0, atol=0)
    torch.cuda.current_stream().wait_stream(stream)
