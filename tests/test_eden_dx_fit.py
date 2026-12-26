"""Direct projection dX policy against the matched training producer."""

import pytest
import torch
from torch import nn

from rtx import _eden_dx_fit as fit
from rtx import experimental_direct_projection as direct
from rtx.experimental_eden_layers import EdenProjection

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


def test_policy():
    w = nn.Parameter(torch.empty(512, 512, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="QKV"):
        EdenProjection(w, gradient_policy="direct", dx_fit="qk")
    with pytest.raises(ValueError, match="direct"):
        EdenProjection(w, dx_fit="all")
    with pytest.raises(ValueError, match="dx_fit"):
        EdenProjection(w, gradient_policy="direct", dx_fit="auto")
    layer = EdenProjection(w, gradient_policy="direct", dx_fit="all")
    assert layer.weight is w and list(layer.state_dict()) == ["weight"]


def sample(*shape):
    return torch.randn(*shape, device="cuda").mul_(0.025).bfloat16()


def equal(a, b):
    for x, y in zip(a, b, strict=True):
        assert x.shape == y.shape and x.dtype == y.dtype
        assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))


@gpu
@pytest.mark.parametrize("d", [512, 768, 1024])
@pytest.mark.parametrize("qk", [False, True])
def test_payload(d, qk):
    from benchmarks.selective_dx import specialize

    m, n = 256, 3 * d if qk else d
    y = sample(m, n)
    y[:32].zero_()
    seeds = torch.tensor([12, 82347597], dtype=torch.int64, device="cuda")
    key = seeds[1:].view(torch.int32)
    for sources in ([], [sample(m, d), sample(n, d)]):
        normal = direct._axes_impl(y, key, sources, seeded=True)
        with specialize(d):
            old = direct._axes_impl(y, key, sources, seeded=True)
        packed = fit._axes(y, seeds, sources, qk, 1)
        equal(old, packed)
        equal(
            [normal[i] for i in (2, 3, 5)] + normal[6:],
            [packed[i] for i in (2, 3, 5)] + packed[6:],
        )
        assert not torch.equal(normal[0], packed[0])
        if qk:
            equal([normal[0][:, d:]], [packed[0][:, d:]])
        if d == 512:
            torch.library.opcheck(fit._axes, (y, seeds, sources, qk, 1))
            u = torch.rand(m * n // 8, device="cuda")
            torch.library.opcheck(fit._axes, (y, u, sources, qk))


@gpu
@pytest.mark.parametrize("qk,prepack", [(False, False), (True, True)])
def test_graph(qk, prepack):
    from types import SimpleNamespace

    from torch._inductor import config

    from rtx.autotune.eden_projection import DirectSchedule
    from rtx.experimental_dx_inductor import ProjectionScaleRounding

    n = 1536 if qk else 512
    x = sample(2, 128, 512).requires_grad_()
    w = nn.Parameter(sample(n, 512))
    dy = sample(2, 128, n)
    layer = EdenProjection(w, gradient_policy="direct", dx_fit="qk" if qk else "all")
    plan = DirectSchedule(prepack=prepack)
    layer._training_plans[layer._key(x)] = SimpleNamespace(config=plan)

    def run(fn):
        torch.cuda.manual_seed(321)
        y = fn(x)
        return [y, *torch.autograd.grad(y, (x, w), dy), torch.cuda.get_rng_state()]

    normal = run(lambda a: direct.direct_projection(a, w, prepack=prepack))
    changed = run(layer)
    equal([normal[i] for i in (0, 2, 3)], [changed[i] for i in (0, 2, 3)])
    assert not torch.equal(normal[1], changed[1])
    rewrite = ProjectionScaleRounding()
    for transform in (None, rewrite):
        torch.compiler.reset()
        with config.patch(post_grad_custom_pre_pass=transform, fx_graph_cache=False):
            compiled = torch.compile(layer, fullgraph=True, dynamic=False)
            results = run(compiled)
            equal(results, run(compiled))
            if transform is None:
                ref = results
            else:
                equal(ref, results)
    assert rewrite.counts["projections"] == int(torch.__version__.startswith("2.15."))


@gpu
def test_isolate_tuning(tmp_path):
    import rtx

    torch.manual_seed(731)
    w = nn.Parameter(sample(1536, 512))
    x = sample(8, 512, 512).requires_grad_()
    policy = rtx.AutotunePolicy.preset("quick", max_trials=4, max_seconds=90)
    state = torch.cuda.get_rng_state()
    for mode in ("standard", "qk", "all"):

        def bind(mode=mode):
            layer = EdenProjection(
                w, gradient_policy="direct", dx_fit=mode, prepack=False
            )
            layer.autotune_(x, output_dir=tmp_path, tuning_policy=policy)
            return layer.tuning_result(x)

        first = bind()
        assert first.evaluated_trials > 0
        second = bind()
        assert second.evaluated_trials == 0 and second.config == first.config
        assert torch.equal(state, torch.cuda.get_rng_state())


@gpu
def test_checkpoint_and_frozen_projection():
    from torch.utils.checkpoint import checkpoint

    x = sample(256, 512).requires_grad_()
    w = nn.Parameter(sample(512, 512))
    layer = EdenProjection(w, gradient_policy="direct", dx_fit="all")
    dy = sample(512, 256).T
    torch.cuda.manual_seed(45)
    dx, dw = torch.autograd.grad(layer(x), (x, w), dy)
    state = torch.cuda.get_rng_state()
    for a, b in ((True, True), (True, False), (False, True)):
        torch.cuda.manual_seed(45)
        x.requires_grad_(a)
        w.requires_grad_(b)
        inputs = [t for t in (x, w) if t.requires_grad]
        expected = [g for t, g in ((x, dx), (w, dw)) if t.requires_grad]
        y = checkpoint(layer, x, use_reentrant=False)
        equal(expected, torch.autograd.grad(y, inputs, dy))
        assert torch.equal(state, torch.cuda.get_rng_state())
