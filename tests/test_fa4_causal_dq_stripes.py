"""Causal dQ final writers must follow the live packed tile bounds on each replay."""
import itertools
from dataclasses import replace

import pytest
import torch


def test_causal_dq_stripe_layout_and_ownership_guards(monkeypatch):
    pytest.importorskip("cutlass")
    from rtx._fa4.sm120.bwd_runtime import _causal_dq_stripe_rows

    dq = torch.empty((2, 8, 128), dtype=torch.bfloat16)
    offsets = torch.arange(3, dtype=torch.int32)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (12, 0))

    def select(guarded=True, splits=(1, 1, 1), grad=dq, cu_q=offsets, cu_k=offsets):
        return _causal_dq_stripe_rows(guarded, *splits, grad, cu_q, cu_k, False)

    assert select() == 256
    assert select(guarded=False) == 0
    for splits in [(2, 1, 1), (1, 2, 1), (1, 1, 2)]:
        assert select(splits=splits) == 0
    assert select(grad=dq.transpose(0, 1)) == 0
    unaligned = torch.empty(dq.numel() + 1, dtype=dq.dtype)[1:].view_as(dq)
    assert select(grad=unaligned) == 0
    assert select(cu_q=offsets[::2]) == select(cu_k=offsets[::2]) == 0
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (12, 1))
    assert select() == 0


@pytest.mark.parametrize("kv_heads", (8, 2))
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph replay")
def test_causal_d128_backward_replays_new_rectangular_offsets(kv_heads):
    if torch.cuda.get_device_capability() != (12, 0) or torch.cuda.get_device_properties(0).multi_processor_count != 36:
        pytest.skip("the causal dQ stripe schedule targets a 36-SM SM120")
    from benchmarks.bench_rtx_fa4 import Case, graph_kernels
    from benchmarks.qualify_fa4_numerics import reference
    from rtx import flash_attention

    # Keep valid static maximums and token counts while moving keys and queries
    # independently. The changes create both an empty-K segment and positive-K
    # entirely masked stripes, then exercise the same counters again on restore.
    base = Case(True, (1024,) * 16, (1024,) * 16, 8, kv_heads, 128, True)
    rect = replace(base, q_lengths=(1536, 0, 1536, *base.q_lengths[3:]),
                   k_lengths=(0, 2048, 513, 1535, *base.k_lengths[4:]))
    assert sum(base.q_lengths) == sum(rect.q_lengths) == sum(rect.k_lengths)

    def offsets(lengths):
        return torch.tensor(list(itertools.accumulate(lengths, initial=0)), dtype=torch.int32, device="cuda")

    cu_q, cu_k = offsets(base.q_lengths), offsets(base.k_lengths)
    rng = torch.Generator(device="cuda").manual_seed(410)
    q, k, v, do = [torch.randn((sum(base.q_lengths), heads, 128), generator=rng, device="cuda",
                               dtype=torch.bfloat16) for heads in (8, kv_heads, kv_heads, 8)]
    inputs = tuple(t.requires_grad_() for t in (q, k, v))

    def train():
        o = flash_attention(*inputs, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
                            max_seqlen_q=2048, max_seqlen_k=2048, causal=True)
        return o, *torch.autograd.grad(o, inputs, do)

    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        train()
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph):
            result = train()
        graph.instantiate()
        symbols = graph_kernels(graph)
        assert sum("init_causal_dq_stripes" in sym for sym in symbols) == 1
        assert all("FlashAttentionBackwardPostprocess" not in sym for sym in symbols)

        for shape in (base, rect, base):
            cu_q.copy_(offsets(shape.q_lengths))
            cu_k.copy_(offsets(shape.k_lengths))
            for t in result:
                t.detach().fill_(float("nan"))
            graph.replay()
            expected = reference(shape, inputs, do, None, chunk_size=128)
            for got, want in zip(result, expected, strict=True):
                got = got.detach().float()
                assert torch.isfinite(got).all()
                assert (got - want).norm() <= 0.012 * want.norm()
            if shape == rect:
                # Empty K for the first segment. The third segment's first
                # 1,023 rows are masked despite its 513 keys.
                assert result[1][:1536].count_nonzero().item() == 0
                assert result[1][1536:2559].count_nonzero().item() == 0
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
