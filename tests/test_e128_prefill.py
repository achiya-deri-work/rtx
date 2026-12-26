"""Inference copies preserve the learned shift and exact balance in each pool."""

import pytest
import torch

from rtx import _routing_reference as ref
from rtx.experimental_e128 import E128Router
from rtx.experimental_parallel_qb import _assign


def test_prefill_snapshot():
    router = E128Router(128)
    before = torch.get_rng_state()
    small = router.for_inference(16)
    assert small.fixed_batch_shape == (16, 512) and not small.training
    assert router.fixed_batch_shape == (64, 512) and router.training
    assert torch.equal(before, torch.get_rng_state())
    for p, q in zip(router.parameters(), small.parameters(), strict=True):
        assert p.requires_grad and not q.requires_grad and p.data_ptr() != q.data_ptr()
        assert torch.equal(p, q)
    for size in (True, 0, 1.0, 3, 24, 128):
        with pytest.raises(ValueError):
            router.for_inference(size)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("batch", [1, 2, 4, 8, 16, 32, 64])
def test_prefill_exact(batch, monkeypatch):
    old = ref._deterministic_tie_break

    def priority(*args, **kwargs):
        v = old(*args, **kwargs)
        return v * 50000 if kwargs["magnitude"] == 1e-6 else v

    n = batch * 512
    gen = torch.Generator(device="cuda").manual_seed(7861)
    x = torch.randn(n, 128, device="cuda", generator=gen).softmax(1)
    out = _assign(x, 735, 1)
    with monkeypatch.context() as p:
        p.setattr(ref, "_deterministic_tie_break", priority)
        for src, actual in zip(x.split(8192), out.split(8192), strict=True):
            expected = ref.balanced_dual_price(src, top_k=4, iterations=1)
            assert torch.equal(expected, actual)
            assert (actual.flatten().bincount(minlength=128) == len(src) // 32).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_prefill_router_matches_training():
    torch.manual_seed(785)
    source = E128Router(768, device="cuda")
    x = torch.randn(32768, 768, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        ref_all = source(x)
        for batch in (64, 32, 16):
            copy = source.for_inference(batch)
            block = x[: batch * 512].contiguous()
            actual = copy(block)
            assert torch.equal(copy.transport(block), source.transport(x)[: len(block)])
            c = actual.expert_ids.shape[1]
            assert torch.equal(actual.expert_ids, ref_all.expert_ids[:, :c])
            assert torch.equal(actual.route_weights, ref_all.route_weights[:, :c])
            assert torch.equal(
                actual.inverse // c, ref_all.inverse[: len(block)] // 1024
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_small_prefill_layer(tmp_path):
    from test_e128_layer import layer_on

    import rtx

    layer = layer_on("cuda")
    policy = rtx.AutotunePolicy.preset("quick", max_trials=2)
    with rtx.inference(layer, policy=policy, cache_dir=tmp_path) as packed:
        packed.router = packed.router.for_inference(1)
        assert layer.router.fixed_batch_shape == (64, 512)
        x = torch.randn(1, 512, 768, device="cuda", dtype=torch.bfloat16)
        y = packed(x)
        assert torch.isfinite(y).all() and torch.equal(y, packed(x[0])[None])
        with pytest.raises(ValueError, match="Fixed routing"):
            packed(x.view(2, 256, 768))
        with pytest.raises(ValueError, match="Fixed routing"):
            packed(x, cu_seqlens=torch.tensor([0, 512], device="cuda"))
        compiled = torch.compile(
            packed, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
        for item in (x, -x):
            result = compiled(item)
            assert torch.isfinite(result).all()
            assert torch.equal(result, compiled(item))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_routing_code_scope():
    from rtx import _routing_hard as hard
    from rtx.experimental_parallel_qb import _one_price

    hard._clear_runtime_caches()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = torch.randn(8192, 128, device="cuda").softmax(1)

        def get(scores, owner):
            return hard._get_plan(
                scores,
                4,
                1,
                64,
                True,
                owner,
                1024,
                "native_warp_fused",
                256,
                4,
                256,
                True,
                pool_builder=_one_price,
                share_pool_stages=True,
            )

        a, b = get(x, 123), get(x, 124)
        assert a.stages is b.stages and a.graph is not b.graph
        for name in ("scores", "current", "phase", "tie", "token", "loads"):
            assert getattr(a, name).data_ptr() != getattr(b, name).data_ptr()
        assert get(x[:512], 125).stages is not a.stages
        other = torch.cuda.Stream()
        other.wait_stream(stream)
        with torch.cuda.stream(other):
            assert get(x, 126).stages is not a.stages
        stream.wait_stream(other)
        y = torch.rand_like(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            left, right = a(x), b(y)
        x.copy_(x.flip(0))
        y.uniform_()
        graph.replay()
        assert left.equal(b(x)) and right.equal(a(y))
        assert not left.equal(right)
        stream.synchronize()
    hard._clear_runtime_caches()
