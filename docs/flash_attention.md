# RTX FlashAttention on SM120

Use `rtx.flash_attention` for BF16 self-attention or cross-attention with first-order autograd. It returns a BF16 tensor with the shape of Q. The two supported environments are Torch 2.15.0+cu132 and 2.14.1+cu132 with CuTe DSL 4.7.0. Install the corresponding RTX requirements. The package includes a private copy of the FA4 runtime. [Installation](installation.md) · [Source provenance and license](../rtx/_fa4/UPSTREAM.md)

## Use PyTorch SDPA and varlen_attn

If a model already calls PyTorch's `scaled_dot_product_attention` or `torch.nn.attention.varlen.varlen_attn`, it can use RTX without changing the model. Register the [FlashAttention providers](https://docs.pytorch.org/docs/2.15/generated/torch.nn.attention.register_flash_attention_impl.html) once per process. Registration leaves the active implementation unchanged.

```python
import torch
import torch.nn.attention as attention
import torch.nn.functional as F
from rtx.torch_attention import register_flash_attention_impls

register_flash_attention_impls()
attention.activate_flash_attention_impl("RTX_MXFP8")
try:
    # SDPA uses [batch, heads, sequence, head_dim].
    q, k, v = torch.randn(3, 2, 8, 2048, 64, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode(), attention.sdpa_kernel(attention.SDPBackend.FLASH_ATTENTION):
        y = F.scaled_dot_product_attention(q, k, v)
finally:
    attention.restore_flash_attention_impl()
```

* **`RTX`** uses BF16 for inference and training. For training, omit `torch.inference_mode()` and keep the provider active through backward.
* **`RTX_MXFP8`** quantizes BF16 inputs internally in `torch.inference_mode()`. Outside that context, including plain `torch.no_grad()`, it uses the same BF16 path as `RTX`. Both providers return BF16 on supported inputs.
* **Scope.** Activation is process-wide. Activate before compilation or CUDA graph capture. Avoid switching providers during live work. Restoration selects PyTorch's default Flash implementation. If another provider was active, reactivate it by name instead.
* **Selection.** The example forces Flash for a compatible workload. Omit the `sdpa_kernel` context to retain automatic backend selection, especially for models that also need arbitrary masks. Calls routed to cuDNN, math, or external FlashAttention packages bypass these providers.
* **Coverage.** RTX handles SM120 BF16 MHA and GQA at head dimensions 64 and 128, with unit last stride, positive scale, and full or causal attention. Packed inputs keep Torch's `[tokens, heads, head_dim]` layout and contiguous CUDA int32 offsets. The adapter also supports `varlen_attn_out` and FP32 log-sum-exp. Unsupported calls such as FP16, dropout, sliding windows, paged KV, single-query decode, and non-square causal SDPA go to the original Flash kernel and retain its restrictions.

Use `rtx.flash_attention` directly for sinks or prequantized Q/K. Direct inference can skip computing log-sum-exp and avoids layout copies that SDPA may require. Timings for the direct API measure a different path.

## Frozen-model inference

Pass ordinary BF16 Q, K, V and `inference_precision="mxfp8"` to quantize both QK and PV inside the operation. This path is forward-only. It preserves model-specific normalization and RoPE when applied after them. Read [the inference guide](attention_inference/README.md) for accuracy, measured workloads and the separate policy for cached decode.

## Native MXFP8 Q/K

Pass the BF16-logical outputs of `RMSNormRoPEScale(output_format="mxfp8")` directly as Q and K, with BF16 V. The SM120 kernel consumes one E8M0 scale per 32 head channels in the score product and its backward replay. It accumulates scores and computes online softmax in FP32, multiplies the probabilities by V with BF16 tensor cores, and returns BF16 output. Autograd keeps Q and K packed and delivers dense first-order gradients to the prologue. Compile the prologue and attention together for training. [Layer example and score scaling](qk_prologue.md)

The initial kernel supports ordinary softmax, dense BSHD and packed THD, causal and bidirectional masks, MHA and GQA, and widths 64 and 128. Applications that need a sink can call the existing BF16 path with differentiable `q.dequantize()` and `k.dequantize()`. Packed causal B16 on the RTX 5090 has an optimized path for 8-head MHA D128 and 8:2 GQA D64 at medium lengths. Uniform causal 8-head MHA D128 with exactly 1,024 tokens per sequence also has a grouped backward for B16 and B32 on the 5090. These schedules use native MX score replay once per backward tile. The general path uses 32×32 tiles and handles deterministic backward.

## Projected MXFP8 training

Use `rtx.MXFP8SelfAttention` for a complete packed self-attention sublayer
on SM120. Pass BF16 model activations. The module owns four bias-free BF16
projections, Q/K RMSNorm weights and a learned gain per query head.
The caller owns sequence packing, position generation, residuals and the
normalization around the sublayer.

```python
import torch
import rtx

attn = rtx.MXFP8SelfAttention(512, num_heads=8, head_dim=64, device="cuda")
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
| Head layout | 8 query heads and 2 or 8 KV heads. D is 64 or 128. It defaults to `embed_dim / 8` |
| Sin and cos | Compact split-half FP32 `[T,D/2]`. Reset positions per sequence as appropriate |
| `cu_seqlens` | CUDA int32 vector of 2–65 entries, nondecreasing from 0 to T. Repeated entries represent empty sequences |
| `max_seqlen` | Host integer from 1 to 8,192 covering each segment on every replay |

All tensors must be contiguous and colocated. The caller guarantees offset
values and bounds. No host read of offsets is needed. Square groups restart
at sequence boundaries. The attention kernel applies `1/sqrt(D)` once.
FP32 `qk_weight` starts at one, with separate Q and K channel vectors shared
across heads. The multiplier `exp(log_gain)` starts at one. Both parameters
stay FP32 under `.bfloat16()`.

### Functional call

Pass ordinary tensors to reuse existing weights or tie projections.
Omit `qk_weight` to skip normalization, `log_gain` for unit gain, and
both tables to skip rotation. Projection weights use PyTorch linear layout.

```python
y = rtx.mxfp8_self_attention(
    x, attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight,
    attn.out_proj.weight, head_dim=attn.head_dim, qk_weight=attn.qk_weight,
    log_gain=attn.log_gain, causal=attn.causal, eps=attn.eps,
    config=attn.config, **batch,
)
```

The module and function share the same implementation. Q/K/V projections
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
The supported projection policy is `projection_precision="bf16"`.

`qkv_projection="auto"` starts from three separate projections. The module
tuner can compare a combined BF16 linear with a shared input gradient.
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
attn = rtx.MXFP8SelfAttention(512, autotune="balanced", device="cuda")
attn.autotune_(x, **batch)
compiled = torch.compile(attn, fullgraph=True, dynamic=False)
```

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
