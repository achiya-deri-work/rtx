"""The published E128 policy must stay local to its own MoE layer."""

import pytest
import torch

import rtx
from rtx.experimental_e128 import E128Router
from rtx.experimental_parallel_qb import route
from rtx.routing import BalancedRouter

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


def layer_on(device):
    layer = rtx.BalancedMoE(
        768,
        128,
        128,
        top_k=4,
        shared_hidden_features=512,
        backend="nvfp4_situ_eden",
        situ_route_gradient="hidden",
        situ_rotation_size=16,
        situ_square_weights=True,
        situ_shared_rotation_size=16,
        device=device,
        autotune="off",
    )
    layer.router = E128Router(768, device=device)
    return layer


def test_conversion_and_checkpoint_policy():
    source = BalancedRouter(128, 128, top_k=4).eval()
    rng = torch.get_rng_state()
    router = E128Router.from_router(source)
    assert torch.equal(rng, torch.get_rng_state())
    assert not router.training and router.autotune == "off"
    assert list(map(id, router.parameters())) == list(map(id, source.parameters()))
    target = E128Router(128)
    assert 0 < target.projection_weight.abs().max() <= 0.04
    checkpoint = router.state_dict()
    target.load_state_dict(checkpoint)
    for x, y in zip(target.parameters(), source.parameters(), strict=True):
        assert torch.equal(x, y)
    with pytest.raises(ValueError, match="policy mismatch"):
        target.load_state_dict({**checkpoint, "_extra_state": "global"})
    with pytest.raises(RuntimeError, match="_extra_state"):
        source.load_state_dict(checkpoint)
    with pytest.raises(ValueError, match="fixed"):
        router.autotune_(None)
    with pytest.raises(ValueError, match="top-four"):
        E128Router.from_router(BalancedRouter(128, 128, top_k=2))
    with pytest.raises(ValueError, match="projection_weight"):
        E128Router.from_router(source.float())


def test_layout_keeps_sample_order():
    model = layer_on("meta")
    x = torch.empty(64, 512, 768, dtype=torch.bfloat16, device="meta")
    flat, cu = model._input_layout(x, None)
    assert flat.shape == (32768, 768) and cu is None
    for z, offsets in [
        (x.view(32, 1024, 768), None),
        (flat[:-1], None),
        (flat, torch.tensor([0, 32768])),
    ]:
        with pytest.raises(ValueError, match="Fixed routing"):
            model._input_layout(z, offsets)
    with pytest.raises(ValueError, match="CUDA BF16"):
        model.router(flat)
    model.router = BalancedRouter(768, 128, top_k=4, device="meta")
    assert model._input_layout(x, None)[1].shape == (65,)


@gpu
def test_layer_training():
    torch.manual_seed(13)
    layer = layer_on("cuda")
    x = torch.randn(
        64, 512, 768, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    dy = torch.randn_like(x)
    inputs = (x, *layer.parameters())
    base = BalancedRouter(
        768,
        128,
        top_k=4,
        affinity_precision="bf16_fp32",
        config=layer.router.config,
        device="cuda",
    )
    for name, p in layer.router.named_parameters():
        setattr(base, name, p)
    flat = x.flatten(0, 1)
    with torch.no_grad():
        logp = layer.router.transport(flat)
        changed = flat.clone()
        changed[:512].neg_()
        second = layer.router.transport(changed)
        assert not torch.equal(logp[:512], second[:512])
        assert torch.equal(logp[512:], second[512:])
    state = torch.cuda.get_rng_state()
    ref = route(base, flat, price_steps=1, bias_offset=-2.0)
    ids = ref.inverse // 1024
    assert (ids.sort(1).values.diff(dim=1) > 0).all()
    assert all(
        (part.flatten().bincount(minlength=128) == 256).all() for part in ids.chunk(4)
    )
    expected = layer._with_shared(flat, layer._situ_routed(flat, ref, 0), x.shape)
    grads = torch.autograd.grad(expected, inputs, dy)
    torch.cuda.set_rng_state(state)
    out = layer(x)
    assert torch.equal(out, expected)
    actual = torch.autograd.grad(out, inputs, dy)
    for u, v in zip(actual, grads, strict=True):
        assert torch.equal(u, v)
    for g in actual[:5]:
        assert torch.isfinite(g).all() and g.abs().max() > 0


@gpu
def test_layer_snapshot(tmp_path):
    torch.manual_seed(71)
    layer = layer_on("cuda")
    x = torch.randn(64, 512, 768, device="cuda", dtype=torch.bfloat16)
    policy = rtx.AutotunePolicy.preset("quick", max_trials=2)
    with rtx.inference(layer, policy=policy, cache_dir=tmp_path) as packed:
        assert type(packed.router) is E128Router and packed.router is not layer.router
        assert torch.equal(packed(x), layer(x))
        assert torch.equal(packed(x.flatten(0, 1)), layer(x).flatten(0, 1))
        assert len(packed._plans) == 1
        compiled = torch.compile(
            packed, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
        ref = torch.compile(
            layer, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
        for z in (x, -x):
            assert torch.equal(compiled(z), ref(z))

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            stage = x.clone()
            for _ in range(3):
                compiled(stage)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = compiled(stage)
            for z in (x, -x):
                stage.copy_(z)
                graph.replay()
                assert torch.equal(out, ref(z))
        torch.cuda.current_stream().wait_stream(stream)
