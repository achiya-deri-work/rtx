# RTX FlashAttention on SM120

Use `rtx.flash_attention` for BF16 self-attention or cross-attention with first-order autograd. It returns a BF16 tensor with the shape of Q. The two supported environments are Torch 2.15.0+cu132 and 2.14.1+cu132 with CuTe DSL 4.9.0. Install the corresponding RTX requirements. The package includes a private copy of the FA4 runtime. [Installation](installation.md) · [Source provenance and license](../rtx/_fa4/UPSTREAM.md)

## Keep your projections

For self-attention and cross-attention, the same function accepts your
projected Q, K and V and returns the attention result before the output
projection. Use dense BF16 tensors in `[batch, sequence, heads, head_dim]`
order or concatenate sequences in `[tokens, heads, head_dim]` order.

```python
# Dense. K and V can come from another stream.
y = rtx.flash_attention(q, k, v, causal=False)

# Packed self-attention. Reuse the offsets on both sides.
y = rtx.flash_attention(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu,
                        max_seqlen_q=bound, max_seqlen_k=bound)

# Packed cross-attention. Each query sequence attends to its own memory.
y = rtx.flash_attention(q, memory_k, memory_v,
                        cu_seqlens_q=cu, cu_seqlens_k=memory_cu,
                        max_seqlen_q=bound, max_seqlen_k=memory_bound)
y = out_proj(y.flatten(-2))
```

Use host length bounds that hold for every replay. Keep offsets on CUDA.
For dense inputs from PyTorch SDPA, transpose axes 1 and 2 before and after
the call. If using the RTX prologue on dense BSHD tensors, specify
`dense_layout="BSHD"` there. Rectangular causal masks use bottom-right
alignment here, whereas PyTorch SDPA uses upper-left alignment.

For packed MXFP8 training with your own **weights**, the
[functional projected call](#functional-call) computes the four linear
projections too. Give it the original activations. Passing precomputed
MXFP8 Q/K to `flash_attention` uses a different arithmetic path.
See the [matched training profiles](transformer_stack/training_review.md).

## Packed MXFP8 training with your projections

Use `rtx.mxfp8_flash_attention` when your model already produces BF16 Q, K
and V. Apply any normalization, RoPE or head gain first. You keep control
of the output projection and any operations between attention and that
projection.

```python
# Self-attention shares the query offsets and length bound.
o = rtx.mxfp8_flash_attention(q, k, v, cu_seqlens_q=cu, max_seqlen_q=bound)
y = out_proj(o.flatten(1))

# Cross-attention pairs slot i with memory slot i.
o = rtx.mxfp8_flash_attention(
    q, memory_k, memory_v,
    cu_seqlens_q=cu, max_seqlen_q=bound,
    cu_seqlens_k=memory_cu, max_seqlen_k=memory_bound,
)
```

* Use packed `[Tq, Hq, D]` queries and `[Tk, Hkv, D]` keys and values on
  SM120. Hq can be 4, 8, 12, 16, 24 or 32. Hkv must divide Hq. D is
  64 or 128. The head and channel axes must
  be contiguous. Token strides from a split QKV projection work directly.
  The BF16 output has Q's shape.
* Each pack has 1–256 slots and at least one token overall. CUDA int32
  offsets start at zero, never decrease and end at the token count.
  Repeated offsets mark empty slots. Supply host length bounds in
  1–8192. Keep offsets and bounds valid on every replay. The function
  checks shapes without reading offset values back to the CPU.
* Set `causal=True` for a bottom-right causal mask. Fully masked rows
  return zero. The score multiplier `scale` defaults to `1 / sqrt(D)`.
* Shared offsets and bounds with the default scale use CuTe self-attention
  without K gain. With 8:8 or 8:2 heads and up to 64 slots, independent packs default to
  Triton and accept a calibrated CuTe plan. Only these two layouts accept
  a custom score scale up to 64 slots, which uses Triton. Larger packs and additional head layouts
  use CuTe at the standard scale for both self- and cross-attention.
  Both paths pack Q, K and V in sequence-local 32×32 blocks.
  Autograd takes the caller's dO, computes all three gradients together,
  accumulates dQ in FP32 and returns requested gradients in BF16.
  First-order gradients use a straight-through approximation. Atomic
  reductions preclude deterministic training.

For repeated training, [calibrate a plan](attention_autotuning/plans.md#packed-self-attention-with-your-own-projections)
with `rtx.autotune.tune_mxfp8_flash_attention`. Pass it as `plan=` on
the forward call. Without a plan there is no timing search.

Use [BF16 attention](#keep-your-projections) for dense inputs, sinks or
other head counts. Use [projected attention](#projected-mxfp8-training)
if RTX should also run the projections. The
[paired measurements](transformer_stack/mxfp8_flash_attention.md)
cover packing costs, gradient differences and peak memory with and
without the surrounding projections. The [20M byte study](byte_attention/cute20/README.md)
compares the fused prologue and attention implementations in training.

## Sliding-window MXFP8 attention

Window distances are inclusive. A query at position `i` is centered on
`i + kv_length - query_length` within its own sequence. A distance of
`-1` leaves that side unbounded. The default `(-1, -1)` preserves full
attention. Set `causal=True` to clip the right side to zero. For example,
`(511, 0)` sees up to 512 keys including the current token, while
`(128, 128)` sees up to 257. Rows with no visible keys return zero.

```python
import rtx.autotune

# Training with BF16 [tokens, heads, head_dim] inputs after RoPE.
options = dict(cu_seqlens_q=cu, max_seqlen_q=bound, window_size=(128, 128))
o = rtx.mxfp8_flash_attention(q, k, v, **options)

# Optional offline calibration uses the same options as the forward.
plan = rtx.autotune.tune_mxfp8_flash_attention(q, k, v, **options)
o = rtx.mxfp8_flash_attention(q, k, v, plan=plan, **options)

# Dense [batch, sequence, heads, head_dim] inference.
with torch.inference_mode():
    y = rtx.flash_attention(q_dense, k_dense, v_dense,
                            inference_precision="mxfp8", window_size=(511, 0))

# Projected self- or cross-attention.
layer = rtx.MXFP8Attention(
    512, num_heads=8, device="cuda", autotune="balanced",
    config=rtx.MXFP8AttentionConfig(window_size=(128, 128)),
)
```

Both CuTe passes skip panels outside the window. Forward traverses the
intersecting KV panels. Backward reverses the interval for each KV tile
and keeps 32-token scale squares aligned to the sequence origin.
Only the boundary warps evaluate per-element window predicates.
For two finite sides the attention work grows linearly with sequence
length at fixed window width. No dense mask is allocated.

* Packed training supports independent query and memory offsets at the
  standard score scale. The existing head and length limits apply.
  Projected layers use Q/K normalization, fixed RoPE tables if supplied,
  output state, BF16 or row-scaled MXFP8 O and BF16 projection backward.
* Direct MXFP8 inference supports packed and dense inputs with positive
  scale. Pass the same window to `rtx.autotune.tune_flash_attention`.
  Window geometry participates in plan validation and cache keys.
* With `RTX_MXFP8_CUTE` or `RTX_MXFP8` active under
  `torch.inference_mode()`, pass `window_size` to Torch's `varlen_attn` or
  `varlen_attn_out`. A generic SDPA mask does not select this implementation.
  Use the direct RTX training API for MXFP8 gradients.

See [the SM120 measurements](mxfp8_window.md) for matched local attention,
ragged inputs and the cost of full attention on the same inputs.

## Use PyTorch SDPA and varlen_attn

If a model already calls PyTorch's `scaled_dot_product_attention` or `torch.nn.attention.varlen.varlen_attn`, it can use RTX without changing the model. Register the [FlashAttention providers](https://docs.pytorch.org/docs/2.15/generated/torch.nn.attention.register_flash_attention_impl.html) once per process. Registration leaves the active implementation unchanged.

```python
import torch
import torch.nn.attention as attention
import torch.nn.functional as F
from rtx.torch_attention import register_flash_attention_impls

register_flash_attention_impls()
attention.activate_flash_attention_impl("RTX_MXFP8_CUTE")
try:
    # SDPA uses [batch, heads, sequence, head_dim].
    q, k, v = torch.randn(3, 2, 8, 2048, 64, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode(), attention.sdpa_kernel(attention.SDPBackend.FLASH_ATTENTION):
        y = F.scaled_dot_product_attention(q, k, v)
finally:
    attention.restore_flash_attention_impl()
```

* **`RTX`** uses BF16 for inference and training. For training, omit `torch.inference_mode()` and keep the provider active through backward.
* **`RTX_MXFP8_CUTE`** uses CuTe DSL for Q/K/V packing and both attention products on eligible Flash calls. Pass ordinary BF16 tensors. The output is BF16.
* **`RTX_MXFP8`** uses the same quantization with automatic selection. It chooses CuTe at both supported head dimensions for the default scale. Full bidirectional head dimension 64 with a custom scale other than 0.125 uses Triton. Finite windows use CuTe.
* **Inference mode matters.** Outside `torch.inference_mode()`, including plain `torch.no_grad()`, both MXFP8 providers use the same BF16 path as `RTX`. Calling `model.eval()` alone leaves that path active.
* **Scope.** Activation is process-wide. Activate before compilation or CUDA graph capture. Avoid switching providers during live work. Restoration selects PyTorch's default Flash implementation. If another provider was active, reactivate it by name instead.
* **Selection.** The example forces Flash for a compatible workload. Omit the `sdpa_kernel` context to retain automatic backend selection, especially for models that also need arbitrary masks. Calls routed to cuDNN, math, or external FlashAttention packages bypass these providers.
* **Coverage.** RTX handles SM120 BF16 MHA and GQA at head dimensions 64 and 128, with unit last stride, positive scale, and full or causal attention. Packed inputs keep Torch's `[tokens, heads, head_dim]` layout and contiguous CUDA int32 offsets. The adapter also supports `varlen_attn_out` and FP32 log-sum-exp. The MXFP8 inference providers also support sliding windows on packed inputs. Other providers and training delegate windowed calls to PyTorch. Unsupported calls such as FP16, dropout, paged KV, single-query decode, and non-square causal SDPA go to the original Flash kernel and retain its restrictions.

Use `rtx.flash_attention` directly for sinks or prequantized Q/K. Direct inference can skip computing log-sum-exp and avoids layout copies that SDPA may require. Timings for the direct API measure a different path.

## Frozen-model inference

Pass ordinary BF16 Q, K, V and `inference_precision="mxfp8"` to quantize both QK and PV inside the operation. This path is forward-only. It preserves model-specific normalization and RoPE when applied after them. Read [the inference guide](attention_inference/README.md) for accuracy, measured workloads and the separate policy for cached decode.

## Native MXFP8 Q/K

Pass the BF16-logical outputs of `RMSNormRoPEScale(output_format="mxfp8")` directly as Q and K, with BF16 V. The SM120 kernel consumes one E8M0 scale per 32 head channels in the score product and its backward replay. It accumulates scores and computes online softmax in FP32, multiplies the probabilities by V with BF16 tensor cores, and returns BF16 output. Autograd keeps Q and K packed and delivers dense first-order gradients to the prologue. Compile the prologue and attention together for training. [Layer example and score scaling](qk_prologue.md)

The initial kernel supports ordinary softmax, dense BSHD and packed THD, causal and bidirectional masks, MHA and GQA, and widths 64 and 128. Applications that need a sink can call the existing BF16 path with differentiable `q.dequantize()` and `k.dequantize()`. Packed causal B16 on the RTX 5090 has an optimized path for 8-head MHA D128 and 8:2 GQA D64 at medium lengths. Uniform causal 8-head MHA D128 with exactly 1,024 tokens per sequence also has a grouped backward for B16 and B32 on the 5090. These schedules use native MX score replay once per backward tile. The general path uses 32×32 tiles and handles deterministic backward.

## Projected MXFP8 training

Use `rtx.MXFP8Attention` for a complete packed self- or cross-attention sublayer
on SM120. Pass BF16 model activations. The module owns four bias-free BF16
projections, Q/K RMSNorm weights and a learned gain per query head.
The caller owns sequence packing, position generation, residuals and the
normalization around the sublayer.

```python
import torch
import rtx

attn = rtx.MXFP8Attention(512, num_heads=8, head_dim=64, device="cuda")
x = torch.randn(1536, 512, dtype=torch.bfloat16, device="cuda", requires_grad=True)
cu = torch.tensor([0, 512, 1536], dtype=torch.int32, device="cuda")
positions = torch.cat([torch.arange(n, device="cuda") for n in (512, 1024)])
freq = 10000.0 ** (-torch.arange(32, device="cuda") / 32)
angles = positions[:, None] * freq
batch = dict(sin=angles.sin(), cos=angles.cos(), cu_seqlens=cu, max_seqlen=1024)

compiled = torch.compile(attn, fullgraph=True, dynamic=False)
y = x + compiled(x, **batch)
y.float().square().mean().backward()
```

For example, `rtx.MXFP8SelfAttention(768, num_heads=12, num_kv_heads=3)`
uses four queries per KV head and a head dimension of 64. The new layouts
require Q/K RMSNorm, fixed compact position tables or no RoPE, output-based
prologue backward and BF16 output-projection backward. They support
BF16 attention output storage and [row-scaled MXFP8 O](transformer_stack/training_memory.md).
Both separate and combined projections work. The following optional precision and
normalization variants remain available with 8:8 and 8:2 heads.

For causal GQA, construct the module with `num_kv_heads=2, causal=True`.
The default is bidirectional MHA. Set `qk_norm=False`, `rope=False` or
`learnable_scale=False` independently to disable each transformation.
Omit both position tables when RoPE is disabled. With Q/K normalization
enabled, the current kernel uses identity tables for that case.
With normalization disabled, rotation uses ordinary FP32 operations before
square packing. These variants can have different memory and runtime costs.

| Input | Contract |
|---|---|
| Activations and result | BF16 `[T, embed_dim]`. T is positive |
| Head layout | 4, 8, 12, 16, 24 or 32 query heads with any positive KV divisor. D is 64 or 128 and defaults to `embed_dim / num_heads` |
| Sin and cos | Compact split-half FP32 `[T,D/2]`. Reset positions per sequence as appropriate |
| `cu_seqlens` | CUDA int32 vector of 2–65 entries, nondecreasing from 0 to T. Repeated entries represent empty sequences |
| `max_seqlen` | Host integer from 1 to 8,192 covering each segment on every replay |

All tensors must be contiguous and colocated. The caller guarantees offset
values and bounds. No host read of offsets is needed. Square groups restart
at sequence boundaries. The attention kernel applies `1/sqrt(D)` once.
FP32 `qk_weight` starts at one, with separate Q and K channel vectors shared
across heads. The multiplier `exp(log_gain)` starts at one. Both parameters
stay FP32 under `.bfloat16()`.

### Projected cross-attention

Pass `attn(x, memory, **inputs)` when query and memory come from different
streams. Omit memory for self-attention. The same module can do both
when their input widths match. The query tensor and returned tensor have shape `[Tq, embed_dim]`.
Memory has shape `[Tk, kv_dim]`, with `kv_dim` defaulting to `embed_dim`.
The packed input contract above applies independently to each side. Match
the number and order of slots. Either side of an individual slot can be
empty. Both total token counts must be positive.

This example reuses the query tensor, positions and frequencies above.
Each query sequence reads a different length of encoder memory.

```python
cross = rtx.MXFP8Attention(512, kv_dim=384, device="cuda", autotune="balanced")
memory = torch.randn(896, 384, device="cuda", dtype=x.dtype, requires_grad=True)
cu_k = torch.tensor([0, 768, 896], device="cuda", dtype=torch.int32)
kpos = torch.cat([torch.arange(n, device="cuda") for n in (768, 128)])
kangles = kpos[:, None] * freq
inputs = dict(cu_seqlens=cu, max_seqlen=1024, cu_seqlens_k=cu_k, max_seqlen_k=768,
              sin=angles.sin(), cos=angles.cos(), sin_k=kangles.sin(), cos_k=kangles.cos())
cross.autotune_(x, memory, **inputs)
y = cross(x, memory, **inputs)
y.float().square().mean().backward()
```

For `causal=True`, query row i can see key j when
`j <= i + length_k - length_q` within the slot. A row without visible keys
has zero output before the optional query residual. Each side has its own
compact rotation tables and square-scale groups. Use `rope=False` to omit
all four tables. The functional `rtx.mxfp8_attention(x, q_weight, k_weight, v_weight, out_weight, memory=memory, ...)` also allows omitting
the rotation on just one side.

Both paths use `MXFP8AttentionConfig`. In cross-attention,
`qkv_projection="combined"` combines K and V only. The backward kernels
write directly to the two slices of the KV projection gradient. Query
gradients still accumulate in FP32. Use `checkpoint_norm` and
`checkpoint_norm_kv` to checkpoint either input norm with its projections.
The earlier `MXFP8SelfAttention` and `MXFP8CrossAttention` classes and
their functional counterparts remain compatible. Only the old cross API
uses the `_q` suffix for query arguments. State dictionaries are unchanged.
See the [RTX 5090 measurements](transformer_stack/cross_attention.md)
for matched training and inference, unequal packs and numerical limits.

### Projected inference with cached K/V

Call `prepare_inference()` on an eval layer after loading its weights and
moving it to the target GPU. The result owns a frozen snapshot. Rebuild it
after any parameter or device change. No training gradients propagate
through it. Input projections honor `projection_precision` and use combined
weights unless explicitly set to separate. With native MXFP8 O, output weights are prepacked once.
The snapshot uses fixed forward scheduling independent of training plans.

```python
# Reuse the packed example above. The snapshot also owns the KV offsets.
frozen = cross.eval().prepare_inference()
kv = frozen.prepare_memory(memory, cu_seqlens=cu_k, max_seqlen=768,
                           sin=kangles.sin(), cos=kangles.cos())
y = frozen(x, kv, **batch)
z = frozen(x, kv, residual=x, **batch)
```

Reuse KV only for unchanged encoder memory, positions and packing.
Prepare it separately for each snapshot. Omit KV for packed self-attention
when the widths match. Inputs are already normalized if the model uses an
outer norm. The snapshot applies the layer's configured Q/K norm and gain.

For causal self-attention use a dense batch with equal prefix lengths.
Pass absolute-position tables for each new token. This example assumes
`prompt` has shape `[B,L,E]` and `token` has shape `[B,E]`.

```python
decoder = rtx.MXFP8Attention(1024, num_kv_heads=2, head_dim=128,
                            causal=True, device="cuda").eval().prepare_inference()
y, cache = decoder.prefill(prompt, capacity=4096, sin=prefix_sin, cos=prefix_cos)
next_y = decoder.decode(token, cache, sin=token_sin, cos=token_cos)
```

Use compact FP32 position tables `[B,L,D/2]` and `[B,D/2]`. Omit both when
RoPE is disabled. Prefill requires 1–64 sequences, `1 <= L <= 8192` and
capacity up to 8192. Full attention needs capacity at least L. For a causal
window `(left, 0)` with finite left, capacity must cover at least
`min(L, left + 1)`. Give it `left + 1` slots to roll indefinitely. Prefill
keeps only the visible suffix, and decode overwrites the oldest K/V row
when full. A smaller cache stops at capacity.
Use one cache per request on the same CUDA
stream. Each eager decode call appends one token to every sequence and
advances `cache.length`. The Python cursor precludes graph capture and
compilation of decode. Retained rows keep their original scales. The new row has
independent scales and decode uses FP32 softmax and weighted sums. Full
prefix evaluation can round differently. See the [measurements and
accuracy limits](transformer_stack/unified.md) before deployment.

### Functional call

Pass ordinary tensors to reuse existing weights or tie projections.
Omit `qk_weight` to skip normalization, `log_gain` for unit gain, and
both tables to skip rotation. Projection weights use PyTorch linear layout.

```python
y = rtx.mxfp8_attention(
    x, attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight,
    attn.out_proj.weight, head_dim=attn.head_dim, qk_weight=attn.qk_weight,
    log_gain=attn.log_gain, causal=attn.causal, eps=attn.eps,
    config=attn.config, **batch,
)
```

Without `plan=`, the function uses the seed schedule. To use a calibrated
schedule, pass `plan=attn.plan_for(x, **batch)` after warming the module.
For explicit weights alone, prepare the plan with
`rtx.autotune.tune_mxfp8_attention`. Both support independent memory packs.
[Plan sharing and compiled calibration](attention_autotuning/plans.md#share-a-plan-between-the-function-and-module)

Q/K/V projections
and view operations stay visible to Inductor. Attention backward coordinates
with the output projection to pack its input gradient. Both score and value
products use MXFP8. Backward uses MXFP8 operands for dP, dV, dQ and dK,
FP32 dQ accumulation and decoded dO correction. It is first-order and uses
nondeterministic atomics. Deterministic mode raises an error. This recipe
supports ordinary softmax without dropout or sinks.

### Saved state and tuning

The default `rtx.MXFP8AttentionConfig(backward_state="output")` reconstructs
normalized Q/K from saved square-scaled values and FP32 inverse RMS. Use
`backward_state="input"` for singular or ill-conditioned affine or rotation
parameters. Without normalization this choice controls the operand saved
for the query gain gradient. V is retained only as packed data and scales.
The default `projection_precision="bf16"` uses BF16 input projections.
Set `projection_precision="mxfp8"` for dynamic MXFP8 Q/K/V GEMMs in self-
and cross-attention. Compatible shapes use the vectorized backward pack
and ping-pong GEMM schedules. Other shapes use the ordinary MXFP8 linear
dispatch. Stored parameters and the input to normalization and RoPE stay
BF16. The internal attention result O defaults to BF16. Its storage and
projection backward arithmetic are independent choices.

```python
config = rtx.MXFP8AttentionConfig(
    projection_precision="mxfp8", output_storage="mxfp8", output_backward="bf16",
)
attention = rtx.MXFP8Attention(512, 8, config=config, autotune="balanced", device="cuda")
```

| `output_storage` | Bytes per 32 values | Output projection |
|---|---:|---|
| `"bf16"` | 64 | BF16 with the original weight |
| `"mxfp8"` | 33 | Native MXFP8 with dynamically row-packed weight |
| `"mxfp8_square"` | 33 | Native MXFP8 with one O scale per sequence-local 32 × 32 square |
| `"mxfp8_residual"` | 49 | BF16 from corrected O, for numerical comparisons |

The [native path](transformer_stack/native_output.md) stores O straight
from the attention accumulator and keeps only its E4M3 payload and E8M0
row scales. By default projection backward computes dO with the original BF16 weight.
The softmax correction and projection dW read the same rounded O. The
[correction reference](transformer_stack/output.md) uses four additional
bits per channel. The model output remains BF16 in all modes.

```python
config = rtx.MXFP8AttentionConfig(
    output_storage="mxfp8",
    max_extra_scratch_bytes=16 * 1024**2,
)
attn = rtx.MXFP8Attention(512, device="cuda", config=config, autotune="balanced")
```

By default dW decodes one tile at a time. With the above allowance, the
tuner may try one temporary BF16 decode during backward for up to 16,384
tokens at eight 64-wide heads. This temporary is shared by dW and delta
and is never retained from forward. The bound covers the whole bucket.

For experimental MXFP8 projection gradients, set `output_backward="mxfp8"`
and use an embedding width divisible by 128. With `output_storage="mxfp8"`,
the dO epilogue rescales decoded O across tokens for dW. With
`output_storage="mxfp8_square"`, dW reuses the forward bytes and scales.
Both modes pack the incoming gradient in two orientations and dynamically
pack the weight. The dO product accumulates in FP32, rounds through BF16
in registers and writes square MXFP8. dW uses FP32 partials and reduction.
This policy needs additional temporary storage for the packed operands and
partial sums, independently of the optional restore budget. The tuner varies
tiles within the requested arithmetic. The default remains BF16 backward.
See [the full-block study](transformer_stack/unified.md) for the gradient
screen failures and training comparison.

For a residual block, pass the skip tensor as `residual` to either API.
This adds the skip to the FP32 projection accumulator before BF16 rounding.
It must match the input shape, device, dtype and contiguous layout. Omit
the external addition when using this option. Pass the same residual to
`autotune_` during warmup. Tuning keeps storage modes and skip paths separate.

`qkv_projection="auto"` starts from three separate projections. The module
tuner can compare a combined linear at the requested precision with a shared input gradient.
Use `rtx.MXFP8AttentionConfig(qkv_projection="combined")` to force this
layout, or `"separate"` to exclude it. Combining requires normalized Q/K,
`backward_state="output"` and fixed RoPE tables when present. Q/K/V still
have independent parameters and checkpoint keys. Concatenating weights
costs temporary storage, and the shared gradient changes BF16 rounding.
Combined backward writes dV directly into its final slice of the QKV
gradient, after FP32 reduction for grouped heads. See the
[four-layer timing and memory measurements](transformer_stack/direct_qkv.md).

To save the normalized activation, pass your existing input LayerNorm or
RMSNorm as `checkpoint_norm` and supply the BF16 residual before that norm.
This is separate from Q/K RMSNorm inside attention.

```python
# norm and attn belong to the caller. Reuse them on every step.
batch = dict(sin=sin, cos=cos, cu_seqlens=offsets, max_seqlen=bound)
# For balanced or cache mode, warm once per bucket before compilation.
attn.autotune_(x, checkpoint_norm=norm, **batch)
x = x + attn(x, checkpoint_norm=norm, **batch)
```

Skip `autotune_` when tuning is off. The norm must operate on the last
dimension only and use contiguous BF16 or FP32 parameters on the same GPU.
RTX converts its output to BF16. The training checkpoint covers the norm
and QKV linears together, leaving attention outside recomputation. It works
with either projection layout. Under `no_grad` the norm still runs and
there is no checkpoint. Its parameters stay in the caller's state dict.
Omit `checkpoint_norm` when passing already normalized activations.

The function and default module use the panel schedule. Set
`autotune="balanced"` on the module to compare eligible FP32-dQ panel plans for
the entire sublayer on first eager use. A grad-enabled call with trainable
inputs includes backward. Use representative offsets for the first batch.
Tuning checks outputs and requested gradients before comparing warmed
CUDA graph replays. It can temporarily use more memory than a normal step.
It preserves existing gradients and the caller's RNG state.

```python
attn = rtx.MXFP8Attention(512, autotune="balanced", device="cuda")
attn.autotune_(x, **batch)
compiled = torch.compile(attn, fullgraph=True, dynamic=False)
```

With `projection_precision="mxfp8"` and at least five trials, the search
can also tune QKV GEMMs. It first compares eligible attention plans,
including combined and separate projections where permitted. It then
screens projection schedules on the actual matrix shapes. Options include
scale packing, CTA tiles, warp counts, traversal, pipeline stages and
independent input and weight gradient schedules. Optional 2-, 4- and
8-way weight-gradient splits use FP32 partials and share
`max_extra_scratch_bytes` with output restoration. The default allowance
is zero. Unsupported shapes fall back to the usual MXFP8 dispatch.

The best individual changes and their combination compete on complete
attention, including requested gradients and the supplied packs. Promotion
requires more than 2% weighted time saved (or a higher configured margin),
more than 1% in each of four timing groups, and no pack over 3% slower.
The tuner keeps projection precision fixed. The frozen inference snapshot
uses its own static schedule.

Warm each balanced bucket outside compilation and CUDA graph capture, using
the same gradient requirements as the actual call. Pass host length lists as
`workload_samples=[lengths_a, lengths_b, ...]` to calibrate across packs.
The selector groups nearby token totals and bounds, keeping the slot count
and gradient mask fixed. Use `autotune="cache"` for reuse with default fallback.
See [plan selection](attention_autotuning/plans.md) and [causal and bidirectional measurements](attention_autotuning/coverage.md). Use `autotune_cache_dir` to override
the persistent winner location. The model checkpoint contains only weights.

Use `rtx.flash_attention` for dense layouts, separate Q/K lengths, row-scaled
Q/K or ordinary BF16. The PyTorch provider leaves training in BF16.
The [historical FA2 and FA4 comparisons](fa4_5090_survey/mx_followup/panels/README.md)
exclude input projections. The [saved memory study](saved_glu/README.md#activation-memory-and-step-time)
includes them.

## Calling the operator

```python
import torch
from rtx import flash_attention

# Dense Q/K/V have shape [batch, sequence, heads, head_dim].
out = flash_attention(q, k, v, causal=True)

# Packed Q and KV each concatenate their own sequences along dimension 0.
# For lengths Q=[96, 192] and K=[173, 257] use offsets [0, 96, 288]
# and [0, 173, 430]. Here the model's Q projection already includes scaling.
out = flash_attention(
    q_packed, k_packed, v_packed,
    cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
    max_seqlen_q=192, max_seqlen_k=257, scale=1.0,
)
```

| Input | Contract |
|---|---|
| Q, K, V | Same SM120 device and BF16 dtype. Dense layout is `[B, S, H, D]`. Packed layout is `[T, H, D]`. K and V have identical shapes. |
| Heads | D is 64 or 128 throughout. Query heads are a positive multiple of KV heads. Each consecutive group of query heads shares one KV head. |
| Packed offsets | Two 1-D int32 tensors on the query device. Each has B+1 elements, starts at zero, is nondecreasing and ends at its own token total. Repeated offsets represent empty sequences. The caller supplies valid offset values. |
| Length bounds | Optional Python integer upper bounds for the longest Q and K sequence respectively. Each defaults to its packed total. Supply tight bounds from the packer when available. Dispatch uses host metadata without synchronizing on GPU offsets. |
| Mask | Bidirectional by default. For causal attention, query row i sees real key j when `j <= i + len_k - len_q`, independently for each sequence. A row with no visible keys returns zero. |
| Scale | Defaults to `1 / sqrt(D)`. A supplied finite host scalar multiplies Q·K. |

### Zero-value sink

Pass `sink_logit=0.0` to give every query head a fixed extra softmax entry. Pass a floating-point tensor of shape `q.shape[:-1]` to supply one differentiable logit per query and head. The virtual entry has a zero value and is visible under both masks. Its logit is in final softmax units, independent of the Q·K scale. A value of `-inf` disables it for an individual row. Use finite logits or `-inf`. The default `None` selects ordinary attention.

```python
sink = torch.zeros(q.shape[:-1], device=q.device, dtype=torch.float32,
                   requires_grad=True)
out = flash_attention(q, k, v, causal=True, sink_logit=sink)
out.float().square().mean().backward()  # also populates sink.grad
```

If the visible real keys contribute mass Z, the sink changes the denominator to Z + exp(s). The numerator stays the weighted sum of real values. This allows a row to attenuate every real value together. The sink kernel includes the virtual entry in the online FP32 normalizer and writes the BF16 output once. The sink backward recomputes centered real-key scores and separates the real and virtual softmax masses. Subtracting a reference value before accumulating score gradients preserves small differences in nearly saturated rows. It uses five temporary FP32 scalars per query/head and reduces KV gradients in a fixed order. On long inputs it reuses each key tile’s score derivatives to compute dQ, dK and dV. This path accumulates dQ in a temporary FP32 tensor and converts it to BF16 once. Enabling deterministic algorithms selects the fixed-order dQ kernel. [Sink optimization and timings](fa4_sink_optimization.md) For an output gradient G, the mathematical sink gradient is `-P_sink * dot(G, unrounded_output)`.

## Scheduling and scope

On the 36-SM RTX 5070 Laptop, long packed bidirectional MHA64 training can use losslessly compressed FP32 gradient scratch. The first eligible eager call builds a small host library using a C++ compiler and CUDA driver headers. Subsequent processes reuse the compiled library. Each captured graph owns its scratch, and the BF16 output and gradient layout stay the same. A cold capture, unsupported allocator or unavailable build dependency uses the ordinary FP32 scratch path. [Qualification and workload bounds](fa4_ordinary_training_goal.md)

Ordinary attention runs the pinned FA4 CuTe kernels. The short packed backward covers causal BF16 D128 with 8 query heads, 2 KV heads, 1–8 sequences and at most 1,024 total tokens independently on each side. On the 36-SM RTX 5070 Laptop, batches of at most two sequences can also use it with host length bounds up to 1,024 per sequence. Small bidirectional D64 MHA grids on this GPU have a four-warp backward schedule and a two-warp dense forward schedule for the qualified shape ranges. For B16 causal GQA on the 36-SM GPU, backward can schedule longer sequences first. It applies to 8 query heads and 2 KV heads, D64 or D128, Q bounds of 1,024–2,048, K bounds of 512–2,048, and 8,192–20,480 total tokens on each side. A device kernel orders sixteen batch IDs from the current Q offsets on every replay. The Q/K/V storage stays in physical batch order. D64 causal B16 with the same length bounds uses a 32-query, 128-key TMA backward tile for both MHA and GQA (8 query heads, 8 or 2 KV heads). [Ordinary training progress, shape coverage and profiler results](fa4_ordinary_training_goal.md) By default the operator uses fixed dispatch. An optional [preflight tuner](attention_autotuning/plans.md) prepares forward and eligible backward choices for BF16, sinks, MXFP8 Q/K or forward-only MXFP8 inference via `rtx.autotune.tune_flash_attention`. Pass the result as `plan=` to `rtx.flash_attention`. The first call can JIT compile kernels and performs no timing search. Warm the forward and backward for a layout before CUDA graph capture. During replay, the values in packed offset buffers can change within the captured shapes and bounds. [Prior two-laptop dispatch study](fa4_sm120_packed_query_split.md)

On the 36-SM GPU, medium B16 D128 forward uses a 64-row tile for causal 8:2 GQA when both length bounds are 1,536–2,048, and for bidirectional 8:2 GQA or 8:8 MHA when both bounds are 1,280–2,048. Each side must have 16,384–22,528 tokens. For ordinary causal D128 backward in the medium range above, both 8:8 MHA and 8:2 GQA can skip a warp’s QK, dP, dK and dV products when every one of its sixteen keys is masked. For 8:8 MHA, the last contributing KV panel can convert each 256-row dQ stripe directly from FP32 to BF16. The counters are private to the backward invocation and use current device offsets at every replay. [Qualification and two-stream replay evidence](fa4_ordinary_training_goal.md#current-release-score)

This API covers first-order training. Dropout, attention bias, arbitrary masks, paged KV, quantized attention and higher-order gradients are outside the qualified scope.

## RTX 5070 Laptop measurements

On the published source, 9 of 25 ordinary BF16 forward-and-backward workloads on the RTX 5070 Laptop meet the sustained speed or capacity target. Six standalone forwards qualify. [Current per-workload results and validation](fa4_ordinary_training_goal.md#current-release-score)

The [batch-16 packed performance study](fa4_packed16_performance.md) extends the five release cases below to long sequences, including fixed-zero and supplied-sink overhead. It also describes the routine 15-case screen.

These original release measurements are warmed CUDA graph replay latencies in microseconds on the 36-SM RTX 5070 Laptop GPU, Torch 2.15.0+cu132. Training includes forward and backward through Q, K and V. All three implementations ran identical seeded inputs with sinks off. The detector case models packed bidirectional cross-attention with pre-scaled Q. It measures the attention operation in isolation.

| Workload | RTX forward | FA4 forward | FA2 forward | RTX training | FA4 training | FA2 training |
|---|---:|---:|---:|---:|---:|---:|
| Dense bidirectional MHA, D64, 2 × 257 | 21.5 | 21.3 | 25.5 | 66.7 | 68.5 | 73.7 |
| Dense causal GQA, D128, 1,536 | 115.4 | 115.9 | 177.0 | 465.2 | 462.3 | 549.6 |
| Packed detector MHA, D64, Q [96, 192], K [173, 257] | 12.3 | 12.3 | 22.1 | 39.2 | 39.2 | 58.4 |
| Packed causal GQA, D128, [129, 257] | 18.2 | 18.2 | 47.0 | **53.1** | **76.3** | **95.3** |
| Packed causal GQA, D128, [1, 1024] | 62.8 | 62.5 | 105.8 | 293.2 | 293.3 | 303.5 |

The short packed GQA schedule gave a **1.44×** paired training speedup over pinned FA4 and **1.79×** over Torch FA2. On the other four workloads, RTX training was within about 1% of pinned FA4 by paired ratios. Forced Torch FlashAttention used `pytorch_flash::flash_fwd_kernel` and `pytorch_flash::flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel` on all five workloads, identified from the captured CUDA graph. Upstream FA4 was pinned to `064643897f27c3d7b2058743d9e4dbdbf0d66325` and its CuTe Python source digest was checked before timing.

Each table cell is the median of six CUDA-event blocks of 40 replays. Each randomized backend order was also measured in reverse. Speedups use the median of the paired ratios. The JSON includes every block, exact kernel symbols, first-call and capture costs, environment versions and independent FP32 errors. Maximum relative L2 error for RTX across these five workloads was 0.00216 for O and 0.00253 across dQ/dK/dV. The broader existing packed sweep on the 5060 and 5070 covers the scheduling decision. This comparison covers ordinary attention. The extended qualification reports sink-enabled timing separately. End-to-end model throughput remains unmeasured. [Raw measurements](fa4_release_5070.json) · [Benchmark harness](../benchmarks/bench_rtx_fa4.py)

## Qualification

The [extended numerical and training qualification](fa4_training_stability.md) covers the corrected sink backward, its performance cost, and the ordinary BF16 path’s accuracy limits.

On the RTX 5070 Laptop GPU, all 19 attention tests passed on each of Torch 2.14.1+cu132 and 2.15.0+cu132. The oracle explicitly appends a zero value and computes FP32 attention per sequence with TF32 disabled. Tests check outputs and first-order gradients for Q/K/V and supplied sink logits, empty sequences, fully masked rows, disabled sinks and signed scales. Both registered forwards passed GPU `torch.library.opcheck`. The suite also exercises fullgraph Inductor training, ordinary and sink-enabled CUDA graph replay with new offset values, and deterministic backward with sliced or broadcast operands. CuTe can emit upstream JIT argument warnings on both stacks. [Per-stack test cases and source hashes](fa4_release_5070.json)

For the timed inputs, the later operand-stride checks take the existing aligned path, and deterministic algorithms are off. These host-side changes leave the captured GPU kernels for those timings unchanged.

## Reproduction

In an environment installed from the matching RTX requirements, with the CUDA toolkit available, run the qualification file on SM120. To reproduce the comparison, use an unmodified upstream checkout at the pinned commit.

```bash
python -m pytest -q tests/test_fa4_*.py
python benchmarks/bench_rtx_fa4.py --fa4-source /path/to/pinned/flash-attention \
    --rtx-source "$PWD" --suite smoke --replays 40 --output /tmp/rtx-fa4.json
```
