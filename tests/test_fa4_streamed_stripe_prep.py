"""Streamed dQ preparation uses live Q and K offsets on every public graph replay."""

from dataclasses import replace
from itertools import accumulate

import pytest
import torch


def test_streamed_q_prep_dispatch_guards(monkeypatch):
    pytest.importorskip("cutlass")
    from rtx._fa4 import interface
    from rtx._fa4.sm120 import bwd_runtime as bwd

    class CacheLookup(Exception):
        pass

    class CaptureKey(dict):
        def __contains__(self, key):
            raise CacheLookup(key)

    # Stop at the production main-kernel cache lookup before compiling or launching.
    monkeypatch.setattr(interface, "_bwd_preprocess", lambda *args, **kwargs: None)
    monkeypatch.setattr(bwd, "_l2_group_bytes", lambda _: 16 << 20)
    monkeypatch.setattr(bwd, "_num_sms", lambda _: 36)

    def select(
        *, q_bound=8192, k_bound=8192, q_total=20480, k_total=20480, batch=16,
        width=128, kv_heads=2, causal=False, deterministic=False, dlse=False,
        target_device=True, contiguous_dout=True, contiguous_offsets=True, aligned_dout=True,
    ):
        monkeypatch.setattr(bwd, "_stream_q_prep_device", lambda _: target_device)
        q = torch.empty((q_total, 8, width), dtype=torch.bfloat16, device="meta")
        k = q.new_empty((k_total, kv_heads, width))
        lse = q.new_empty((8, q_total), dtype=torch.float32)
        cu_q = q.new_empty((batch + 1,), dtype=torch.int32)
        cu_k = cu_q if contiguous_offsets else q.new_empty((2 * batch + 2,), dtype=torch.int32)[::2]
        dout = q if contiguous_dout else q.new_empty((8, q_total, width)).transpose(0, 1)
        if not aligned_dout:
            dout = q.new_empty(q.numel() + 1)[1:].view_as(q)
        with pytest.raises(CacheLookup) as lookup:
            bwd.flash_attn_bwd(
                q, k, k, q, dout, lse, softmax_scale=width ** -0.5, causal=causal, local=False,
                window_size_left=None, window_size_right=None, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
                seqused_q=None, seqused_k=None, max_seqlen_q=q_bound, max_seqlen_k=k_bound,
                deterministic=deterministic, dq=q, dk=k, dv=k, dlse=lse if dlse else None,
                learnable_sink=None, fake_mode=True, compile_cache=CaptureKey(),
            )
        return dict(zip(bwd.DKDV_KEY_FIELDS, lookup.value.args[0], strict=True))

    selected = select()
    assert selected["stream_q_prep"] is True
    assert selected["dq_stripe_rows"] == 512
    assert not selected["retire_dq_after_head"]
    assert select(q_bound=6144, k_bound=8192, q_total=16384, k_total=24576) == selected
    assert select(target_device=False) == {**selected, "stream_q_prep": False, "dq_stripe_rows": 0}
    for options in (
        {"q_bound": 6143}, {"k_bound": 8193}, {"q_total": 16383}, {"k_total": 24577},
        {"batch": 15}, {"width": 64}, {"kv_heads": 8}, {"causal": True},
        {"deterministic": True}, {"dlse": True},
        {"contiguous_dout": False}, {"contiguous_offsets": False}, {"aligned_dout": False},
    ):
        chosen = select(**options)
        assert chosen["stream_q_prep"] is False, options
        assert chosen["dq_stripe_rows"] == 0, options


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph replay")
def test_streamed_q_prep_public_replay_with_rectangular_offsets():
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (device.major, device.minor, device.multi_processor_count) != (12, 0, 36):
        pytest.skip("streamed dQ preparation targets a 36-SM SM120")

    from benchmarks.bench_rtx_fa4 import CASES, graph_kernels, input_data
    from benchmarks.qualify_fa4_numerics import reference
    from rtx import flash_attention

    canonical = CASES["b16_8k_bidi_gqa128"]
    # Empty K spans two dQ stripes in segment 1. Empty Q spans two KV panels
    # in segment 3. Both packed tensor sizes stay fixed, with ragged Q and K tails.
    ragged = replace(
        canonical,
        q_lengths=(8191, 577, 3584, 0, 2048, 96, 1535, 129, *canonical.q_lengths[8:]),
        k_lengths=(8191, 0, 3969, 192, 2048, 96, 1537, 127, *canonical.k_lengths[8:]),
    )
    assert sum(ragged.q_lengths) == sum(canonical.q_lengths)
    assert sum(ragged.k_lengths) == sum(canonical.k_lengths)
    inputs, dout, options = input_data(canonical, seed=773)
    options["cu_seqlens_k"] = options["cu_seqlens_k"].clone()

    def training_step():
        out = flash_attention(*inputs, **options)
        return out, *torch.autograd.grad(out, inputs, dout)

    training_step()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        actual = training_step()
    graph.instantiate()
    symbols = graph_kernels(graph)
    assert sum("init_streamed_dq_stripes" in name for name in symbols) == 1
    assert all("FlashAttentionBackwardPreprocess" not in name for name in symbols)
    assert all("FlashAttentionBackwardPostprocess" not in name for name in symbols)

    old_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        expected_canonical = reference(canonical, inputs, dout, None, chunk_size=128)
        for replay, case in enumerate((canonical, ragged, canonical)):
            q_offsets = tuple(accumulate(case.q_lengths, initial=0))
            k_offsets = tuple(accumulate(case.k_lengths, initial=0))
            for arg, offsets in (("cu_seqlens_q", q_offsets), ("cu_seqlens_k", k_offsets)):
                tensor = options[arg]
                tensor.copy_(tensor.new_tensor(offsets))
            for tensor in actual:
                tensor.detach().fill_(float("nan"))
            graph.replay()

            expected = (expected_canonical if case is canonical
                        else reference(case, inputs, dout, None, chunk_size=128))
            for name, got, want, lengths, offsets in zip(
                ("O", "dQ", "dK", "dV"), actual, expected,
                (case.q_lengths, case.q_lengths, case.k_lengths, case.k_lengths),
                (q_offsets, q_offsets, k_offsets, k_offsets), strict=True,
            ):
                got = got.detach().float()
                assert torch.isfinite(got).all(), (replay, name)
                error = got - want
                assert error.norm() <= 0.012 * want.norm(), (replay, name)
                assert error.abs().max() <= 0.04 * want.abs().max() + 2e-5, (replay, name)
                if case is ragged:
                    tails = [end - 1 for n, end in zip(lengths, offsets[1:], strict=True) if n % 128]
                    assert torch.all(error[tails].norm(dim=-1) <= 0.04 * want[tails].norm(dim=-1) + 2e-5), name

            if case is ragged:
                for tensor in actual[:2]:
                    assert tensor[q_offsets[1]:q_offsets[2]].count_nonzero().item() == 0
                for tensor in actual[2:]:
                    assert tensor[k_offsets[3]:k_offsets[4]].count_nonzero().item() == 0
    finally:
        torch.set_float32_matmul_precision(old_precision)
