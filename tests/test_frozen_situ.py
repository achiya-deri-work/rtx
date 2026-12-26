"""Packed SiTU snapshots retain neither training weights nor stale assignments."""

import pytest
import torch

import rtx
from benchmarks.compare_situ_mx import inputs, mx_experts
from rtx._frozen_situ import ForwardPlan, FrozenMX, FrozenNV, _plans
from rtx.experimental_mxfp8_glu import saved_situ_experts
from rtx.experimental_situ_moe import situ_eden_routed_experts

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


@pytest.fixture
def snapshot_compilation():
    # Independent snapshots specialize the same forward code objects.
    # Keep cold and tuned plans together within each test's compile budget.
    torch.compiler.reset()
    yield
    torch.compiler.reset()


def test_scatter_only_on_full_permutations():
    def plans(n, c, d=256):
        return _plans(
            torch.empty(n, d, device="meta"),
            torch.empty(4, c, device="meta"),
            torch.empty(n, 2, device="meta"),
        )

    full = plans(256, 128)
    assert len(full) == 9
    assert full[1] == ForwardPlan("register", True)
    assert sum(p.grouped_scales for p in full) == 3
    assert all(p.scatter for p in full if p.grouped_scales)
    for choices in (plans(255, 128), plans(128, 64), plans(256, 128, 384)):
        assert choices == (
            ForwardPlan(),
            ForwardPlan("register"),
            ForwardPlan("pingpong"),
        )


def test_fixed_scale_splits_both_inference_caches(monkeypatch):
    from types import SimpleNamespace

    from rtx.autotune import frozen_situ

    workloads = {}

    def select(module, args, plans, policy, cache, family, workload, *, reference_plan):
        workloads.setdefault(family, []).append(workload)
        return reference_plan

    monkeypatch.setattr(frozen_situ, "select_frozen", select)
    x = torch.empty(256, 256, device="meta")
    ids = x.new_empty((4, 128))
    args = x, ids, ids, x.new_empty((256, 2))
    plan = ForwardPlan()
    for fixed in (False, True):
        bank = SimpleNamespace(h=128, square_weights=True, fixed_weight_scale=fixed)
        model = SimpleNamespace(routed=bank, shared=[bank], policy=None, cache_dir=None)
        frozen_situ.select_plan(bank, args, (plan,), 0, None, None)
        frozen_situ.select_reuse(model, args, 0, plan, plan)
    assert set(workloads) == {"frozen_situ_experts", "frozen_situ_input"}
    for dynamic, fixed in workloads.values():
        assert dynamic != fixed


@gpu
@pytest.mark.parametrize("c", [32, 128])
@pytest.mark.parametrize("h,square", [(128, True), (128, False), (256, False)])
@torch.inference_mode()
def test_frozen_expert_controls(c, h, square):
    (x, gu, w, v), ids, inv, _ = inputs((4, c, 2, 256, h))
    config = mx_experts(1, c)
    mx = FrozenMX(gu, w, config)
    nv = FrozenNV(gu, w, square_weights=square)
    for a in (x, x * 3, torch.zeros_like(x)):
        expected = saved_situ_experts(a, gu, w, (ids, v, inv), config=config)
        assert torch.equal(mx(a, ids, v, inv), expected)
        expected = situ_eden_routed_experts(
            a,
            gu,
            w,
            (ids, v, inv),
            route_gradient="hidden",
            rotation_size=16,
            square_weights=square,
        )
        for plan in _plans(a, ids, inv, h):
            assert torch.equal(nv(a, ids, v, inv, plan), expected)
    if h != 128:
        with pytest.raises(ValueError, match="native H128"):
            nv(x, ids, v, inv, ForwardPlan("short_wide"))
    if c < 128:
        with pytest.raises(ValueError, match="Scatter"):
            nv(x, ids, v, inv, ForwardPlan(scatter=True))


@gpu
@pytest.mark.usefixtures("snapshot_compilation")
@pytest.mark.parametrize(
    "h,square,fixed",
    [(128, True, True), (128, True, False), (128, False, False), (256, False, False)],
)
@pytest.mark.parametrize("tune", [False, True])
def test_snapshot_layouts_and_reuse(tmp_path, h, square, fixed, tune):
    torch.manual_seed(41)
    layer = rtx.BalancedMoE(
        256,
        8,
        h,
        top_k=2,
        shared_hidden_features=256,
        backend="nvfp4_situ_eden",
        situ_route_gradient="hidden",
        situ_rotation_size=16,
        situ_square_weights=square,
        situ_fixed_weight_scale=fixed,
        autotune="off",
        device="cuda",
    )
    with torch.no_grad():
        layer.router.projection_weight.normal_(0, 0.02)
    x = torch.randn(2, 128, 256, device="cuda", dtype=torch.bfloat16)
    cu = torch.tensor([0, 120, 256], device="cuda", dtype=torch.int32)
    policy = rtx.AutotunePolicy.preset("quick", max_trials=2)
    src = torch.nn.ModuleList([layer, layer])
    with rtx.inference(
        src, policy=policy, cache_dir=tmp_path, tune_shared_input=tune
    ) as packed:
        model = packed[0]
        assert model.routed.fixed_weight_scale is fixed
        if fixed:
            assert (model.routed.outer == 2**-10).all()
        assert model is packed[1] and src.training and layer.training
        assert all(
            name.startswith("router.") and not p.requires_grad
            for name, p in model.named_parameters()
        )
        flat = x.flatten(0, 1)
        for a, offsets in ((flat, None), (x, None), (flat, cu), (flat[:251], None)):
            expected = layer(a, cu_seqlens=offsets)
            assert torch.equal(model(a, cu_seqlens=offsets), expected)
        assert len(model._plans) == 3
        assert len(model._reuse_plans) == (3 if tune else 0)
        assert set(model._shared_plans) == {(flat.device, 256), (flat.device, 251)}
        assert list(tmp_path.rglob("observations.jsonl"))
        fn = torch.compile(
            model, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
        ref = torch.compile(
            layer, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
        for a in (flat, -flat * 4):
            assert torch.equal(fn(a), ref(a))
        y = model(flat)
        with rtx.inference(
            layer, policy=policy, cache_dir=tmp_path, tune_shared_input=tune
        ) as another:
            assert torch.equal(another(flat), y)
        for p in layer.parameters():
            p.zero_()
        assert torch.equal(y, model(flat))
        with pytest.raises(TypeError, match="dtype"):
            model.bfloat16()
        with pytest.raises(RuntimeError, match="inference"):
            model.train()
    with torch.enable_grad(), pytest.raises(RuntimeError, match="inference"):
        model(flat)


@gpu
@torch.inference_mode()
def test_unstable_timings_only_reuse_checked_seed(tmp_path, monkeypatch):
    import json

    from rtx.autotune import frozen_situ as tuner

    x = torch.arange(16, device="cuda", dtype=torch.float32).view(4, 4)
    ids = torch.arange(4, device="cuda").view(2, 2)
    args = (x, ids, x, ids.t())
    plans = (ForwardPlan(), ForwardPlan("pingpong"))
    policy = rtx.AutotunePolicy.preset("quick", max_trials=2).for_pass()

    def noisy(graph, **kwargs):
        graph.replay()
        return [1.0, 3.0], {"sampling": {"collection": {"stationary": False}}}

    monkeypatch.setattr(tuner, "measure_graph_batches", noisy)
    monkeypatch.setattr(tuner, "_warm_measurement_graph", lambda graph: graph.replay())

    def valid(a, *args):
        return a + 1

    with pytest.warns(RuntimeWarning, match="without installing a winner"):
        result = tuner.select_plan(valid, args, plans, 0, policy, tmp_path)
    assert result == plans[0]
    log = tmp_path / "frozen_situ" / "observations.jsonl"
    rows = [json.loads(line)["outcome"] for line in log.read_text().splitlines()]
    assert rows and all(r["max_abs_error"] == 0 for r in rows)
    assert all(not r["metadata"]["sampling"]["collection"]["stationary"] for r in rows)

    def invalid(a, *args):
        return a * float("nan")

    with pytest.raises(
        RuntimeError, match="correctness_error: Frozen SiTU output mismatch"
    ):
        tuner.select_plan(invalid, args, plans, 0, policy, tmp_path / "invalid")


@gpu
@torch.inference_mode()
@pytest.mark.parametrize("d,k", [(256, 1), (512, 3), (768, 4), (768, 6), (1024, 8)])
def test_grouped_scale_scatter(d, k):
    from rtx.experimental_situ_moe import _scatter

    n = 256
    x = torch.randn(n * d + 1, device="cuda", dtype=torch.bfloat16)
    for offset in (0, 1):
        a = x[offset : offset + n * d].view(n, d)
        a[0].zero_()
        eq = a.float().abs().amax(1).clamp(2**-12, 2**12).sqrt()
        outer = (eq.amax() / 1536).reshape(1)
        inv = torch.randperm(n * k, device=a.device).view(n, k)
        ref = _scatter(a, outer, eq, inv)
        got = _scatter(a, outer, eq, inv, True)
        for u, v in zip(ref, got, strict=True):
            assert torch.equal(u.view(torch.uint8), v.view(torch.uint8))


@gpu
@pytest.mark.parametrize("panel,offset", [(0, 0), (128, 1), (256, 8), (384, 0)])
@torch.inference_mode()
def test_square_snapshot_bytes(panel, offset):
    from rtx.experimental_situ_moe import _square_weights

    e, d, h = 4, 768, 128
    if panel == 256:
        d = 512

    def weight(rows, cols):
        raw = torch.empty(e * rows * cols + offset, device="cuda", dtype=torch.bfloat16)
        return raw[offset:].view(e, rows, cols)

    gu = weight(2 * h, d)
    w = weight(d, h)
    torch.manual_seed(712)
    for std in (0.0, 1e-5, 0.02, 2.0):
        gu.normal_(std=std)
        w.normal_(std=std)
        nv = FrozenNV(gu, w, panel=panel)
        for gate, src, q, s in ((True, gu, nv.g, nv.sg), (False, w, nv.b, nv.sb)):
            f = nv.outer[:1] if gate else nv.outer[1:]
            a, b, *_ = _square_weights(
                src.flatten(0, 1), f, e, gate, gate, 0 if gate else panel
            )
            assert torch.equal(a, q)
            assert torch.equal(b.view(torch.uint8), s.view(torch.uint8))


@pytest.mark.usefixtures("snapshot_compilation")
@pytest.mark.parametrize("count", [0, 1, 2])
@pytest.mark.parametrize("tune", [False, True])
@torch.inference_mode()
def test_shared_plan_reuse_across_routing_pools(tmp_path, monkeypatch, count, tune):
    """Exercise the real snapshot dispatch without running the device kernels."""
    from torch import nn

    from rtx import _frozen_situ as frozen
    from rtx._frozen_eden import _plans as dense_plans
    from rtx.autotune import frozen_situ as tuner

    class Router(nn.Module):
        autotune = "off"

        def __init__(self):
            super().__init__()
            self.register_buffer(
                "projection_weight", torch.zeros(1, dtype=torch.bfloat16)
            )

        def forward(self, x, cu_seqlens=None):
            n = x.shape[0]
            return (
                torch.arange(n).view(1, n),
                torch.ones(1, n),
                torch.arange(n).view(n, 1),
            )

    class Routed(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.register_buffer("outer", torch.ones(2))
            self.square_weights = True
            self.fixed_weight_scale = kwargs["fixed_weight_scale"]
            self.h = 128

        def forward(self, x, ids, weights, inv, plan):
            return x.float()

    class Shared(frozen.FrozenShared):
        def __init__(self, gu, w):
            nn.Module.__init__(self)
            self.h = w.shape[1]

        def forward(self, x, gate, tile, k128):
            return torch.full_like(x, 2 if gate == "pingpong" else 1)

    seen = []
    combined = []
    from rtx import _frozen_banks

    def together(model, x, ids, v, inv, route, dense):
        return x + 2 * len(model.shared)

    monkeypatch.setattr(_frozen_banks, "shared_input", together)
    policy = rtx.AutotunePolicy.preset("quick", max_trials=3)

    def select(run, args, plans, effort, root, family, workload, *, reference_plan):
        if family == "frozen_situ_input":
            assert (
                tune
                and reference_plan == plans[0]
                and not plans[0].enabled
                and plans[1].enabled
            )
            assert workload["shared"] == [384] * count and workload["square_weights"]
            assert torch.equal(run(*args, plans[0]), run(*args, plans[1]))
            combined.append((len(args[0]), workload["pools"]))
            return plans[1]
        (x,) = args
        assert family == "frozen_eden_situ"
        assert effort == policy.for_pass() and root == tmp_path
        assert workload == {
            "shape": [len(x), 128, 384, 128],
            "precision": "nvfp4_row_46",
        }
        assert plans == dense_plans(True, 384) and reference_plan == plans[0]
        assert run(x, plans[-1]).eq(2).all()
        seen.append(len(x))
        return plans[-1]

    monkeypatch.setattr(frozen, "FrozenNV", Routed)
    monkeypatch.setattr(frozen, "FrozenShared", Shared)
    monkeypatch.setattr(
        tuner, "select_plan", lambda module, args, plans, *rest: plans[0]
    )
    monkeypatch.setattr(tuner, "select_frozen", select)
    layer = nn.Module()
    layer.d_model = 128
    layer.router = Router()
    layer.situ_square_weights = True
    layer.situ_fixed_weight_scale = False
    layer.gate_up = layer.down = nn.Linear(1, 1)
    layer.shared_gate_up = [nn.Linear(1, 1)] * count
    layer.shared_down = [nn.Linear(384, 1)] * count
    model = frozen.FrozenSiTUMoE(layer, policy, tmp_path, tune_shared_input=tune)
    x = torch.zeros(2, 128, 128, dtype=torch.bfloat16)
    flat = x.flatten(0, 1)
    compiled = torch.compile(model, backend="eager", fullgraph=True, dynamic=False)
    assert compiled(flat).eq(count).all()
    assert not seen and not model._shared_plans
    for a in (x, flat, flat[:251]):
        assert model(a).eq(2 * count).all()
    assert compiled(flat).eq(2 * count).all()
    assert seen == ([256, 251] if count else [])
    assert len(model._plans) == 3
    assert combined == ([(256, 2), (256, 0), (251, 0)] if count and tune else [])
    model.to(device="cpu")
    assert not model._plans and not model._shared_plans and not model._reuse_plans


def test_input_search_is_explicit():
    with rtx.inference() as session:
        assert not session.tune_shared_input
    with rtx.inference(tune_shared_input=True) as session:
        assert session.tune_shared_input
    with (
        pytest.raises(TypeError, match="tune_shared_input"),
        rtx.inference(tune_shared_input="yes"),
    ):
        pass
