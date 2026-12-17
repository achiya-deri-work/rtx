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

### Projected MXFP8 self-attention experiment

For packed training, the private [projected attention helper](../rtx/_qk_mxfp8_projected.py) runs Q/K normalization, split-half RoPE, gain, square MXFP8 attention and a BF16 output projection in one call. It accepts eight query heads, two or eight KV heads, and D64 or D128. This is a separate numerical recipe from the public Q/K-only path. [Training results and precision limits](fa4_5090_survey/mx_followup/panels/README.md)

```python
import rtx
from rtx._qk_mxfp8_projected import packed_projected_attention

# Construct once. The attention kernel already applies 1/sqrt(D).
prologue = rtx.RMSNormRoPEScale(8, 64, initial_scale=1., output_format="mxfp8", device=q.device)
y = packed_projected_attention(prologue, q, k, v, weight, sin, cos, cu, bound, causal=False)
```

Use contiguous BF16 THD inputs, BF16 weight shaped [output width, 8 × D], FP32 tables shaped [T, D/2] and contiguous CUDA int32 offsets. Supply 1–64 segments with a positive total length and a shared upper bound at most 8,192. Offsets begin at zero, end at T and may repeat. The caller guarantees those values on every replay. The helper uses FP32 gradient accumulation, first-order autograd and nondeterministic atomics. The default is schedule 8. Pass a validated offline winner via `schedule=` to override it.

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

Ordinary attention runs the pinned FA4 CuTe kernels. The short packed backward covers causal BF16 D128 with 8 query heads, 2 KV heads, 1–8 sequences and at most 1,024 total tokens independently on each side. On the 36-SM RTX 5070 Laptop, batches of at most two sequences can also use it with host length bounds up to 1,024 per sequence. Small bidirectional D64 MHA grids on this GPU have a four-warp backward schedule and a two-warp dense forward schedule for the qualified shape ranges. For B16 causal GQA on the 36-SM GPU, backward can schedule longer sequences first. It applies to 8 query heads and 2 KV heads, D64 or D128, Q bounds of 1,024–2,048, K bounds of 512–2,048, and 8,192–20,480 total tokens on each side. A device kernel orders sixteen batch IDs from the current Q offsets on every replay. The Q/K/V storage stays in physical batch order. D64 causal B16 with the same length bounds uses a 32-query, 128-key TMA backward tile for both MHA and GQA (8 query heads, 8 or 2 KV heads). [Ordinary training progress, shape coverage and profiler results](fa4_ordinary_training_goal.md) This release uses fixed dispatch. The first call can JIT compile kernels and performs no timing search. Warm the forward and backward for a layout before CUDA graph capture. During replay, the values in packed offset buffers can change within the captured shapes and bounds. [Prior two-laptop dispatch study](fa4_sm120_packed_query_split.md)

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
