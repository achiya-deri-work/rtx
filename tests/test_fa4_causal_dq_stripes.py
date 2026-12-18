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


def test_causal_mha128_compressed_scratch_dispatch(monkeypatch):
    pytest.importorskip("cutlass")
    from rtx._fa4 import interface
    from rtx._fa4.sm120 import bwd_runtime as bwd, compressed_scratch, packed_grad

    def no_launch(*args, **kwargs):
        pass

    class Main:
        def __contains__(self, key):
            main_keys.append(key)
            return True

        def __getitem__(self, key):
            return no_launch

    class TritonKernel:
        def __getitem__(self, grid):
            return no_launch

    requests = []
    preprocessed = []
    main_keys = []
    allocation = "aligned"
    num_sms = 36

    def scratch(shape, device):
        requests.append(shape)
        if allocation == "unavailable":
            return None
        storage = torch.empty(shape[0] + 32, dtype=torch.float32, device=device)
        start = (-storage.data_ptr() % 128) // 4 + (allocation == "misaligned")
        return storage[start:start + shape[0]]

    def preprocess(out, dout, dpsum, lse, lse_log2, dq_accum, *args, **kwargs):
        preprocessed.append((dpsum, lse_log2, dq_accum))

    monkeypatch.setattr(compressed_scratch, "try_scratch", scratch)
    monkeypatch.setattr(interface, "_bwd_preprocess", preprocess)
    monkeypatch.setattr(interface, "_bwd_postprocess_convert", no_launch)
    monkeypatch.setattr(packed_grad, "init_causal_dq_stripes", TritonKernel())
    monkeypatch.setattr(packed_grad, "order_packed_batches", TritonKernel())
    monkeypatch.setattr(bwd, "_l2_group_bytes", lambda _: 16 << 20)
    monkeypatch.setattr(bwd, "_num_sms", lambda _: num_sms)
    monkeypatch.setattr(bwd, "_stream_q_prep_device", lambda _: num_sms == 36)
    monkeypatch.setattr(bwd, "_deterministic_head_split", lambda *args: 1)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (12, 0))

    def select(
        *, q_bound=2048, k_bound=2048, q_total=20480, k_total=20480, batch=16,
        kv_heads=8, dim=128, dtype=torch.bfloat16, strided=False, **overrides,
    ):
        q = torch.empty((q_total, 8, dim), dtype=dtype)
        k = q.new_empty((k_total, kv_heads, dim))
        dout = q.new_empty((8, q_total, dim)).transpose(0, 1) if strided else q
        lse = q.new_empty((8, q_total), dtype=torch.float32)
        offsets = q.new_empty((batch + 1,), dtype=torch.int32)
        settings = dict(
            softmax_scale=dim ** -0.5, causal=True, local=False, window_size_left=None,
            window_size_right=None, cu_seqlens_q=offsets, cu_seqlens_k=offsets,
            seqused_q=None, seqused_k=None, max_seqlen_q=q_bound, max_seqlen_k=k_bound,
            deterministic=False, dq=q, dk=k, dv=k, dlse=None, learnable_sink=None,
            fake_mode=False, compile_cache=Main(),
        )
        bwd.flash_attn_bwd(q, k, k, q, dout, lse, **(settings | overrides))
        return preprocessed.pop(), main_keys.pop()

    reference_views, reference_key = select()
    assert len(requests) == 1
    assert requests[0] == (sum(t.numel() for t in reference_views),)
    assert len({t.untyped_storage().data_ptr() for t in reference_views}) == 1
    assert dict(zip(bwd.DKDV_KEY_FIELDS, reference_key))["dq_stripe_rows"] == 256

    for allocation in ("unavailable", "misaligned"):
        views, key = select()
        assert key == reference_key
        assert len({t.untyped_storage().data_ptr() for t in views}) == 3
        assert [(t.shape, t.stride()) for t in views] == [(t.shape, t.stride()) for t in reference_views]
    assert len(requests) == 3

    allocation = "aligned"
    select(q_bound=1024, k_bound=512, q_total=8192, k_total=8192)
    assert len(requests) == 4
    for options in (
        {"q_bound": 1023}, {"k_bound": 511}, {"q_bound": 2049}, {"k_bound": 2049},
        {"q_total": 8191}, {"k_total": 8191}, {"q_total": 20481}, {"k_total": 20481},
        {"batch": 15}, {"kv_heads": 2}, {"dim": 64}, {"dtype": torch.float16},
        {"strided": True}, {"causal": False}, {"fake_mode": True}, {"deterministic": True},
        {"window_size_left": 2048}, {"aux_tensors": []}, {"aux_scalars": []},
        {"backward_tile": 1},
    ):
        select(**options)
        assert len(requests) == 4, options

    num_sms = 32
    select()
    assert len(requests) == 4


@pytest.mark.parametrize(
    "kv_heads, allocation", [(8, "compressed"), (8, "fallback"), (2, "ordinary")],
    ids=("mha-compressed", "mha-fallback", "gqa"),
)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph replay")
def test_causal_d128_backward_replays_new_rectangular_offsets(monkeypatch, kv_heads, allocation):
    if torch.cuda.get_device_capability() != (12, 0) or torch.cuda.get_device_properties(0).multi_processor_count != 36:
        pytest.skip("the causal dQ stripe schedule targets a 36-SM SM120")
    from benchmarks.bench_rtx_fa4 import Case, graph_kernels
    from benchmarks.qualify_fa4_numerics import reference
    from rtx import flash_attention
    from rtx._fa4.sm120 import compressed_scratch

    try_scratch = compressed_scratch.try_scratch
    if allocation == "compressed":
        probe = try_scratch((1024,), torch.device("cuda", torch.cuda.current_device()))
        if probe is None:
            pytest.skip("compressed allocation unavailable")
        del probe
    acquired = []

    def record_scratch(shape, device):
        slab = None if allocation == "fallback" else try_scratch(shape, device)
        acquired.append(slab is not None and slab.data_ptr() % 128 == 0)
        return slab

    monkeypatch.setattr(compressed_scratch, "try_scratch", record_scratch)
    expected_allocation = [] if allocation == "ordinary" else [allocation == "compressed"]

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
        assert acquired == expected_allocation
        acquired.clear()
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph):
            result = train()
        graph.instantiate()
        symbols = graph_kernels(graph)
        assert acquired == expected_allocation
        assert sum("FlashAttentionBackwardPreprocess" in sym for sym in symbols) == 1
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
