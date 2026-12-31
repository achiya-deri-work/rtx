"""Explicit plan selection for direct attention outside compilation and capture."""
import hashlib
from collections import Counter
from functools import lru_cache
from itertools import accumulate
from pathlib import Path

import torch

from ..attention import (
    _CUTE_INFERENCE_TILE, _window, FlashAttentionPlan, _interleaved_gqa, _normalize, _plan_signature, flash_attention,
)
from . import attention_plans


@lru_cache(maxsize=4)
def _revision(family):
    root = Path(__file__).resolve().parents[1]
    sources = [Path(__file__), root / "attention.py", root / "autotune/attention_plans.py",
               root / "autotune/mxfp8_attention.py"]
    if family == "inference":
        sources.append(root / "kernels/mx_attention_cute.py")
    if family in ("inference", "qk"):
        sources.extend([root / "_attention_inference.py", root / "kernels/attention_inference.py",
                        root / "kernels/qk_prologue.py", root / "formats/qk_mxfp8.py",
                        *root.glob("_qk_mxfp8*.py"), *root.glob("kernels/qk_mxfp8*.py")])
    else:
        sources.extend([root / "_fa4_backend.py", root / "_fa4_sink.py", *root.glob("_fa4/**/*.py")])
    h = hashlib.sha256()
    for path in sorted(sources):
        h.update(path.read_bytes())
    return h.hexdigest()


def _profile(samples, packed, tq, tk, batch, nq, nk):
    if samples is None:
        return None
    if not packed or isinstance(samples, torch.Tensor):
        raise ValueError("workload_samples require packed inputs and host lengths")

    def lengths(row, total, bound):
        if (not isinstance(row, (list, tuple)) or len(row) != batch
                or any(type(n) is not int or not 0 <= n <= bound for n in row)
                or sum(row) != total):
            raise ValueError("each side must match its slots, token count and length bound")
        return list(row)

    pairs = []
    for row in samples:
        if isinstance(row, (list, tuple)) and len(row) == 2 and isinstance(row[0], (list, tuple)):
            a, b = row
        else:
            a = b = row
        pairs.append([lengths(a, tq, nq), lengths(b, tk, nk)])
    if not pairs:
        raise ValueError("workload_samples must be nonempty")
    return pairs


# (forward tile, backward tile). The dense and packed BF16 paths can
# profit from changing both sides at D64. Keep the search linear in size.
_TILES = ((0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (0, 2), (1, 2), (4, 0), (0, 3), (1, 3), (2, 3),
          (_CUTE_INFERENCE_TILE, 0))


def _choices(family, d, nq, nk, batch, heads, causal, backward, *, scale=1.0):
    # IDs 1..3 change the forward. IDs 4 and 5 keep the default forward
    # and change only backward. Always compare the whole operation.
    if family == "inference":
        from .._attention_inference import default_tile, prefer_cute
        seed = default_tile(nq, heads, batch, d, causal)
        # Benchmark the other backend first, including its packing costs.
        other = (seed,) if prefer_cute(d, causal, scale) else ((11,) if scale > 0 else ())
        forward = (0, *other, *(i for i in range(1, 4 if d == 64 else 3) if i != seed))
        return (*forward, 7) if causal and nq <= 65535 * 64 else forward
    if family == "sink":
        return (0, 1, 2, 3, 4) if backward else (0, 1, 2, 3)
    forward = (0, 1, 2, 3) if d == 64 else (0, 1, 2)
    if not backward:
        return forward
    if family == "qk":
        return (*forward, 4, 5)
    if torch.are_deterministic_algorithms_enabled() or min(nq, nk) < 512:
        return forward
    return (0, 6, 5, 1, 4, 2, 3) if d == 64 else (0, 4, *forward[1:])


def _plan(signature, index):
    return FlashAttentionPlan(signature, *_TILES[index])


def tune_flash_attention(
    q, k, v, *, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=None, max_seqlen_k=None,
    causal=False, scale=None, sink_logit=None, inference_precision=None, workload_samples=None,
    tuning_policy=None, autotune_cache_dir=None, cache_only=False, window_size=(-1, -1),
) -> FlashAttentionPlan:
    """Prepare a plan for rtx.flash_attention on a fixed tensor layout.

    Match the forward options and gradient requirements. Supply a list of
    host length vectors for packed self-attention or (q_lengths, kv_lengths)
    pairs for cross-attention. Both totals stay fixed across examples.
    """
    if torch.compiler.is_compiling():
        raise RuntimeError("tune_flash_attention runs outside compilation")
    mx, cq, ck, batch, nq, nk, scale = _normalize(
        q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal, scale)
    if not q.is_cuda or not q.numel() or not k.numel():
        raise ValueError("tuning requires nonempty CUDA inputs")
    if inference_precision not in (None, "mxfp8"):
        raise ValueError("invalid inference_precision")
    inference = inference_precision == "mxfp8"
    causal, window = _window(window_size, causal)
    if window != (-1, -1) and (not inference or scale <= 0):
        raise ValueError("finite windows require MXFP8 inference with positive scale")
    if mx and inference or sink_logit is not None and (inference or mx):
        raise ValueError("sinks, packed Q/K and MXFP8 inference are separate modes")
    tensor_sink = isinstance(sink_logit, torch.Tensor)
    if tensor_sink:
        if (sink_logit.shape != q.shape[:-1] or not sink_logit.is_floating_point()
                or sink_logit.device != q.device):
            raise ValueError("expected a floating sink logit per query and head")
    elif sink_logit is not None and (type(sink_logit) not in (int, float) or sink_logit != 0):
        raise ValueError("expected a zero or per-query sink logit")
    family = "inference" if inference else "qk" if mx else "sink" if sink_logit is not None else "bf16"
    inputs = (q, k, v, sink_logit) if tensor_sink else (q, k, v)
    mask = tuple(t.requires_grad and torch.is_grad_enabled() for t in inputs)
    if inference and any(mask):
        raise RuntimeError("MXFP8 inference is forward-only")
    profile = _profile(workload_samples, cq is not None, q.size(-3), k.size(-3), batch, nq, nk)
    signature = _plan_signature(q, k, v, batch, nq, nk, causal, scale, inference_precision, sink_logit, mx, window)
    # The packed ABI reads real payload and scale strides in the kernel.
    # Inspect these only here. Dynamo sees a logical QK tensor in the caller.
    layout = tuple((tuple(t.payload.stride()), tuple(t.scales.stride())) for t in (q, k)) if mx else None
    policy = attention_plans.effort(tuning_policy, any(mask))
    choices = _choices(family, q.size(-1), nq, nk, batch, q.size(-2), causal, any(mask), scale=scale)

    if window != (-1, -1):
        # Tile 0 already uses one of the 4-warp two-stage candidates.
        other = 1 if q.size(-1) == 64 and not causal and nq >= 1024 else 2
        choices = (0, other, 3, 7) if q.size(-1) == 64 else (0, 7)
    if any(mask) and _interleaved_gqa(mx, q, k, batch, nq, nk, causal):
        choices = (0, 8, 9, 10, *choices[1:])

    def evaluate():
        def leaf(i, t):
            if mx and i < 2:
                from ..formats.qk_mxfp8 import make_qk_mxfp8_tensor
                t = make_qk_mxfp8_tensor(t.payload, t.scales, t.dtype)
            else:
                t = t.detach()
            return t.requires_grad_(mask[i])

        tensors = tuple(leaf(i, t) for i, t in enumerate(inputs))
        leaves = tuple(t for t in tensors if t.requires_grad)
        sink = tensors[3] if tensor_sink else sink_logit
        if leaves:
            gen = torch.Generator(device=q.device).manual_seed(7319)
            dy = torch.randn(q.shape, device=q.device, dtype=q.dtype, generator=gen)

        def offsets(row):
            return torch.tensor(list(accumulate(row, initial=0)), device=q.device, dtype=torch.int32)

        def example(pair):
            cu_q, cu_k = (cq, ck) if pair is None else (offsets(pair[0]), offsets(pair[1]))

            def run(index):
                y = flash_attention(*tensors[:3], cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, sink_logit=sink,
                                    max_seqlen_q=nq, max_seqlen_k=nk, causal=causal, scale=scale,
                                    inference_precision=inference_precision, window_size=window, plan=_plan(signature, index))
                grads = torch.autograd.grad(y, leaves, dy) if leaves else ()
                return (y.detach(), *grads)
            return run

        counts = Counter((tuple(a), tuple(b)) for a, b in profile) if profile else {None: 1}
        examples = [(weight, example(pair)) for pair, weight in counts.items()]
        return attention_plans.measure(examples, choices, policy)

    with torch.cuda.device(q.device):
        index = attention_plans.select(
            "flash_attention_" + family,
            (q.numel() // q.size(-1), k.size(-3), q.size(-1)), (signature[1:], layout), _revision(family),
            choices, policy, autotune_cache_dir, evaluate, cache_only=cache_only, profile=profile,
        )
    return _plan(signature, index)
