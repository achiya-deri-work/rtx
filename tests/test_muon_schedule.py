"""Numerical and graph-lifetime checks for the packed Muon schedules."""

import copy
from types import SimpleNamespace

import pytest
import torch

import rtx
from rtx.autotune.effort import AutotunePolicy
from rtx.kernels.expert_gram_sym import SymGram
from rtx.kernels.expert_muon_apply import BF16Apply
from rtx.optim import Muon, _muon_schedule
from rtx.optim._gram import dense_solve
from rtx.optim._muon_schedule import Schedule, norm_parts, options, tune_banks
from rtx.optim._tuning import Search

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120",
)
cuda = {"device": "cuda", "dtype": torch.bfloat16}


def build(h, width, e, state=None, *, grad_norm="auto"):
    layers = torch.nn.ModuleList(
        [
            rtx.BalancedMoE(
                width,
                e,
                h,
                top_k=4,
                num_shared_experts=0,
                shared_hidden_features=128,
                backend="nvfp4_situ_eden",
                situ_route_gradient="hidden",
                situ_rotation_size=16,
                situ_square_weights=h == 128,
                autotune="off",
                **cuda,
            )
            for _ in range(2)
        ]
    )
    if state is not None:
        layers.load_state_dict(state)
    return layers, Muon(layers, autotune="off").enable_delayed_experts_(
        grad_norm=grad_norm
    )


@gpu
@pytest.mark.parametrize("dim", [512, 768, 1024])
@pytest.mark.parametrize("count", [2, 12])
def test_square_solve(dim, count):
    torch.manual_seed(468)
    x = torch.randn(count, dim, dim, **cuda)
    x[0].zero_()
    x = x / x.norm(dim=(1, 2), keepdim=True).clamp_min_(1e-7)
    plan = tuple(
        SymGram(
            rows=dim, width=dim, bf16=True, stages=3, single_barrier=True, poly=poly
        )
        for poly in (False, True)
    )
    assert torch.equal(dense_solve(x, 5, plan), dense_solve(x, 5, None))


def test_stream_and_vector_options(monkeypatch):
    monkeypatch.setattr(_muon_schedule, "norm_parts", lambda *_: (0, 0))

    def variants(shape, mx=False):
        writers = [None, (torch.empty(shape, device="meta"), None)]
        group = (
            _muon_schedule._MXGroup([], writers)
            if mx
            else SimpleNamespace(writers=writers)
        )
        return [
            (p.stream_grad, p.vector_apply)
            for p in options(group)
            if p.stream_grad or p.vector_apply
        ]

    assert variants((100, 1024, 256)) == [(True, True), (True, False), (False, True)]
    assert not variants((100, 1024, 256), mx=True)
    assert not variants((60, 768, 256))
    assert not variants((100, 1024, 128))
    for kwargs in ({"columns": 1}, {"publish_unroll": 2}, {"pair_mode": "apply"}):
        with pytest.raises(ValueError, match="Vector stores"):
            BF16Apply(down=False, vector_store=True, **kwargs)


@gpu
@pytest.mark.parametrize("h,d,e", [(128, 512, 8), (256, 768, 60), (256, 1024, 100)])
def test_overlap_resume_and_repair(h, d, e):
    torch.manual_seed(901)
    model, serial = build(h, d, e)
    for p, _ in serial._delayed.writers:
        p.grad = torch.randn_like(p)
    serial.step(max_grad_norm=1.0)
    _, test = build(h, d, e, model.state_dict())
    test.load_state_dict(copy.deepcopy(serial.state_dict()))
    for p, _ in test._delayed.writers:
        p.grad = torch.zeros_like(p)
    group = test._delayed
    group.worker = torch.cuda.Stream()
    modes = [options(group)[2], Schedule(chunk=3, early=True, split=True)]
    modes.extend(p for p in options(group) if p.stream_grad or p.vector_apply)
    if norm_parts(group.outer.device, e, h, d)[0]:
        modes.append(Schedule(chunk=25, split=True, partial=True))
    for mode in modes:
        group.schedule = mode
        test.capture_step_()
        for i in range(3):
            for (p, w), (q, v) in zip(
                serial._delayed.writers, group.writers, strict=True
            ):
                p.grad.normal_()
                if i == 1:
                    p.grad[0].zero_()
                q.grad.copy_(p.grad)
                if i == 2 and w.pack.gate:
                    w.next.fill_(1e-12)
                    v.next.fill_(1e-12)
            for opt in (serial, test):
                opt.step(max_grad_norm=1.0)
            assert torch.equal(test.last_grad_norm, serial.last_grad_norm)
            assert torch.equal(group.state_dict(), serial._delayed.state_dict())
            for (p, w), (q, v) in zip(
                serial._delayed.writers, group.writers, strict=True
            ):
                assert torch.equal(w.m, v.m) and torch.equal(w.master, v.master)
                assert torch.equal(w.payload, v.payload)
            assert serial.expert_repairs == test.expert_repairs
    assert test.expert_repairs >= 2 * len(modes)


@gpu
def test_banks_tune_cache_private_state(tmp_path):
    _m, opt = build(128, 512, 8)
    group = opt._delayed
    snapshots = [
        x.clone() for _, w in group.writers for x in (w.master, w.payload, w.next)
    ]
    policy = AutotunePolicy.preset("quick", max_trials=3)
    rng = torch.cuda.get_rng_state()
    tune_banks(opt, Search(("balanced", policy, tmp_path), {}))
    assert torch.equal(rng, torch.cuda.get_rng_state())
    report = opt.muon_results["delayed"]
    assert report["winner"] not in report["rejected"]
    expected = group.schedule
    group.schedule = None
    opt.muon_results.clear()
    tune_banks(opt, Search(("cache", None, tmp_path), {}))
    assert opt.muon_results["delayed"]["winner"] == report["winner"]
    assert group.schedule == expected
    after = [x for _, w in group.writers for x in (w.master, w.payload, w.next)]
    assert all(torch.equal(a, b) for a, b in zip(snapshots, after, strict=True))
    assert all(
        p.grad is None and set(opt.state[p]) == {"master"} for p, _ in group.writers
    )
    for file in tmp_path.rglob("*.json"):
        file.write_text("{}")
    opt.muon_results.clear()
    tune_banks(opt, Search(("cache", None, tmp_path), {}))
    assert group.schedule is None and not opt.muon_results


@gpu
def test_mx_overlap_capture_and_rule_change(tmp_path):
    def make(state=None):
        model = torch.nn.ModuleList(
            [
                rtx.BalancedMoE(
                    512,
                    8,
                    128,
                    top_k=4,
                    num_shared_experts=0,
                    shared_hidden_features=128,
                    backend="mxfp8",
                    autotune="off",
                    **cuda,
                )
                for _ in range(2)
            ]
        )
        if state is not None:
            model.load_state_dict(state)
        return model, Muon(model, autotune="off")

    torch.manual_seed(235)
    model, serial = make()
    for p in serial._slots:
        p.grad = torch.randn_like(p)
    serial.step(max_grad_norm=1.0)
    _model, opt = make(model.state_dict())
    opt.load_state_dict(copy.deepcopy(serial.state_dict()))
    for p in opt._slots:
        p.grad = torch.zeros_like(p)
    policy = AutotunePolicy.preset("quick", max_trials=3)
    opt._gram_plans = {}
    tune_banks(opt, Search(("balanced", policy, tmp_path), {}))
    assert "mx_experts" in opt.muon_results
    group = opt._mx_schedule
    group.schedule = options(group)[2]
    group.worker = torch.cuda.Stream()
    for steps in (5, 4):
        for obj in (serial, opt):
            obj.param_groups[0]["ns_steps"] = steps
        opt.capture_step_()
        for _ in range(3):
            for p, q in zip(serial._slots, opt._slots, strict=True):
                p.grad.normal_()
                q.grad.copy_(p.grad)
            serial.step(max_grad_norm=1.0)
            opt.step(max_grad_norm=1.0)
            for p, q in zip(serial._slots, opt._slots, strict=True):
                for key in ("master", "momentum_buffer"):
                    assert torch.equal(serial.state[p][key], opt.state[q][key])
            for a, b in zip(serial._units, opt._units, strict=True):
                assert all(
                    torch.equal(t.view(torch.uint8), v.view(torch.uint8))
                    for t, v in zip(a.data, b.data, strict=True)
                )


@gpu
@pytest.mark.parametrize("h,compiled", [(128, False), (256, True)])
def test_gradient_partials_and_accumulation(h, compiled):
    from rtx.optim._grad_norm import _partials, global_norm

    torch.manual_seed(3645)
    model, opt = build(h, 512, 8, grad_norm="fused")
    x = torch.randn(1024, 512, requires_grad=True, **cuda)

    def loss(x):
        return sum(layer(x).float().square().mean() for layer in model)

    fn = (
        torch.compile(loss, fullgraph=True, options={"triton.cudagraphs": False})
        if compiled
        else loss
    )

    def backward():
        opt.zero_grad()
        x.grad = None
        fn(x).backward()

    def check(fresh):
        params = [p for p in model.parameters() if p.grad is not None]
        for p, leaf in opt._norm_leaves.items():
            assert (_partials(p.grad, leaf) is not None) == fresh
        reference = global_norm(params, {})
        torch.testing.assert_close(
            opt._global_norm(params), reference, rtol=1e-6, atol=0
        )
        return reference

    backward()
    check(True)
    fn(x).backward()
    check(False)
    backward()
    for i, p in enumerate(opt._norm_leaves):
        if i % 2:
            p.grad.mul_(2)
        else:
            p.grad = torch.zeros_like(p.grad)
    check(False)
    opt.zero_grad(set_to_none=False)
    assert all(leaf.grad is None for leaf in opt._norm_leaves.values())
    fn(x).backward()
    check(False)
    backward()
    reference = check(True)
    opt.step(max_grad_norm=1e-6)
    torch.testing.assert_close(opt.last_grad_norm, reference, rtol=1e-6, atol=0)
    assert 0 < opt._clip < 1
    if compiled:
        # Routing caches are stream-local. Warm the stream used by capture.
        parent = torch.cuda.current_stream()
        stream = torch.cuda.Stream()
        stream.wait_stream(parent)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            backward()
            with torch.cuda.graph(graph, stream=stream):
                backward()
        parent.wait_stream(stream)
        opt.capture_step_()
        for _ in range(2):
            graph.replay()
            reference = check(True)
            opt.step(max_grad_norm=1e-6)
            torch.testing.assert_close(opt.last_grad_norm, reference, rtol=1e-6, atol=0)


@gpu
def test_norm_tuning_and_cache(tmp_path):
    from rtx.optim._grad_norm import ExpertNorm

    m, opt = build(128, 512, 8)
    unit = m[0]._rtx_routed
    ids = torch.empty(8, 384, device="cuda", dtype=torch.int32)
    policy = AutotunePolicy.preset("balanced")
    norm = unit.norm
    norm.search = Search(("balanced", policy, tmp_path), {})
    before = torch.cuda.get_rng_state()
    norm.select(ids, unit.plan)
    assert torch.equal(before, torch.cuda.get_rng_state())
    record = next(iter(norm.search.results.values()))
    assert record["winner"] in (0, 1) and record["budget"] == 2
    assert not record["rejected"]
    cached = ExpertNorm(unit, "auto")
    cached.search = Search(("cache", None, tmp_path), {})
    cached.select(ids, unit.plan)
    assert cached.by_shape == norm.by_shape
    assert cached.select(ids[:, :128], unit.plan) == (None, None)
    assert all(p.grad is None for p in opt._norm_leaves)
    _, off = build(128, 512, 8, grad_norm="torch")
    assert not off._norm_leaves
    with pytest.raises(ValueError, match="grad_norm"):
        build(128, 512, 8, grad_norm="typo")
