"""Launch the pinned FlashAttention-4 CuTe kernels behind the RTX operators."""

import torch

from ._fa4.sm120.head_groups import (
    backward_packed_mha128_groups,
    use_packed_mha128_groups,
    use_packed_mha128_grad_layout,
)


def forward(q, k, v, cu_q, cu_k, max_q, max_k, causal, scale, tile=0):
    """Return contiguous BF16 output and head-major natural-log FP32 LSE."""
    from ._fa4.interface import _flash_attn_fwd

    # For a short dense MHA grid, two warps covering 32 query rows expose
    # more independent work than a full-width consumer tile.
    tile_mn = None
    if (
        cu_q is None and cu_k is None and not causal
        and q.shape[-2:] == k.shape[-2:] == (8, 64)
        and q.shape[0] == 2 and 256 < max_q <= 288 and 256 <= max_k <= 320
        and torch.cuda.get_device_properties(q.device).multi_processor_count == 36
    ):
        tile_mn = (32, 64)
    elif (
        cu_q is not None and cu_k is not None and cu_q.numel() == 17
        and q.shape[-2:] == (8, 128) and k.shape[-2:] in ((2, 128), (8, 128))
        and (not causal or k.shape[-2] == 2)
        and (1536 if causal else 1280) <= min(max_q, max_k) and max(max_q, max_k) <= 2048
        and 16384 <= q.shape[0] <= 22528 and 16384 <= k.shape[0] <= 22528
        and torch.cuda.get_device_properties(q.device).multi_processor_count == 36
    ):
        # The dense-grid estimate can select 128 rows for this packed
        # workload. Four warps over 64 rows are faster on these medium batches.
        tile_mn = (64, 64)
    elif use_packed_mha128_groups(q, k, v, cu_q, cu_k, max_q, max_k, causal):
        tile_mn = (64, 64)
    if tile:
        if tile not in (1, 2, 3) or (tile == 3 and q.size(-1) != 64):
            raise ValueError("invalid BF16 attention tile")
        tile_mn = {1: (64, 64), 2: (128, 64), 3: (64, 128)}[tile]
    with torch.cuda.device(q.device):
        out, lse, _, _, _ = _flash_attn_fwd(
            q, k, v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=max_q,
            max_seqlen_k=max_k,
            causal=causal,
            softmax_scale=scale,
            return_lse=True,
            tile_mn=tile_mn,
        )
    return out, lse


def backward(q, k, v, out, dout, lse, cu_q, cu_k, max_q, max_k, causal, scale, dlse=None, backward_tile=0):
    """Differentiate both attention outputs and preserve the RTX gradient layout."""
    from ._fa4.interface import _flash_attn_bwd

    deterministic = torch.are_deterministic_algorithms_enabled()
    with torch.cuda.device(q.device):
        if (
            not backward_tile and not deterministic and dlse is None
            and use_packed_mha128_groups(q, k, v, cu_q, cu_k, max_q, max_k, causal)
            and use_packed_mha128_grad_layout(q, out, dout, lse)
        ):
            return backward_packed_mha128_groups(
                q, k, v, out, dout, lse, cu_q, cu_k, max_q, max_k, scale,
            )
        return _flash_attn_bwd(
            q, k, v, out, dout, lse,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=max_q,
            max_seqlen_k=max_k,
            causal=causal,
            softmax_scale=scale,
            dlse=dlse,
            deterministic=deterministic,
            sm120_backward_tile=backward_tile,
            dq=torch.empty_like(q, memory_format=torch.contiguous_format),
            dk=torch.empty_like(k, memory_format=torch.contiguous_format),
            dv=torch.empty_like(v, memory_format=torch.contiguous_format),
        )


def forward_with_sink(q, k, v, cu_q, cu_k, max_q, max_k, causal, scale, sink, tile=0):
    """Launch the sink-inclusive online softmax and return its natural-log LSE."""
    from ._fa4_sink import forward_with_sink as launch

    return launch(q, k, v, cu_q, cu_k, max_q, max_k, causal, scale, sink, tile)


def backward_with_sink(q, k, v, dout, cu_q, cu_k, max_q, max_k, causal, scale, sink, dlse=None, backward_tile=0):
    from ._fa4_sink import backward_with_sink as launch

    return launch(q, k, v, dout, cu_q, cu_k, max_q, max_k, causal, scale, sink, dlse, backward_tile)
