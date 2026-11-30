"""Packed D64 and D128 backward must use the live final key panel on every graph replay."""
from dataclasses import replace
from itertools import accumulate

import pytest
import torch

from test_fa4_attention import fp32_oracle


@pytest.mark.parametrize("width", (64, 128))
@pytest.mark.parametrize("kv_heads", (8, 2))
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph replay")
def test_bidirectional_ragged_key_warps(kv_heads, width, monkeypatch, fp32_oracle):
    if torch.cuda.get_device_capability() != (12, 0) or torch.cuda.get_device_properties(0).multi_processor_count != 36:
        pytest.skip("the ragged key-warp guard targets the 36-SM SM120")

    from benchmarks.bench_rtx_fa4 import Case, input_data
    from benchmarks.qualify_fa4_numerics import reference
    from rtx import flash_attention
    from rtx._fa4.interface import _flash_attn_bwd
    from rtx._fa4.sm120.bwd_runtime import DKDV_KEY_FIELDS

    aligned = Case(True, (1280,) * 16, (1280,) * 16, 8, kv_heads, width, False)
    # Move Q and K separately. Key lengths straddle the 16-row warp and
    # 128-row panel boundaries, including the last warp's first key at 112.
    ragged = replace(aligned, q_lengths=(1920, 0, 1920, *aligned.q_lengths[3:]),
                     k_lengths=(0, 2048, 1025, 2047, 16, 2032, 17, 2031,
                                1136, 1936, 1137, 1935, 128, 1920, 1153, 1919))
    inputs, dout, opts = input_data(aligned, 381)
    opts.update(cu_seqlens_k=opts["cu_seqlens_k"].clone(), max_seqlen_q=2048)

    def train():
        out = flash_attention(*inputs, **opts)
        return out, *torch.autograd.grad(out, inputs, dout)

    class BackwardCache(dict):
        def __getitem__(self, key):
            self.selected = key
            return super().__getitem__(key)

    cache = BackwardCache()
    monkeypatch.setattr(_flash_attn_bwd, "compile_cache", cache)
    # At the exact 1280 bound all 16 key sequences must fill ten panels.
    # A looser bound permits ragged replays with the same total token count.
    for max_k, guarded in ((2049, False), (1280, False), (2048, True)):
        opts["max_seqlen_k"] = max_k
        train()
        assert cache.selected[0] == "sm120_dkdv"
        config = dict(zip(DKDV_KEY_FIELDS, cache.selected, strict=True))
        assert config["skip_masked_warps"] is guarded
        assert config["dq_stripe_rows"] == 0 and not config["retire_dq_after_head"]

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = train()
    for shape in (aligned, ragged, aligned):
        for arg, lengths in (("cu_seqlens_q", shape.q_lengths), ("cu_seqlens_k", shape.k_lengths)):
            opts[arg].copy_(opts[arg].new_tensor(list(accumulate(lengths, initial=0))))
        for t in result:
            t.detach().fill_(float("nan"))
        graph.replay()
        expected = reference(shape, inputs, dout, None, chunk_size=128)
        for got, want in zip(result, expected, strict=True):
            assert (got.detach().float() - want).norm() <= 0.012 * want.norm()
        if shape == ragged:
            # Empty K for segment zero; empty Q for segment one.
            for t in result[:2]:
                assert t[:1920].count_nonzero().item() == 0
            for t in result[2:]:
                assert t[:2048].count_nonzero().item() == 0
