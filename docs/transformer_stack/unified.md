# Projected attention in a transformer block

18 December 2026 · RTX 5090 · PyTorch 2.14.1+cu132 · [Raw results](unified.json.gz)

Use [MXFP8Attention](../flash_attention.md#projected-mxfp8-training) with
`memory=` for cross-attention. For an encoder constrained by activation
memory, the first configuration worth trying is `output_storage="mxfp8"`
with the default BF16 projection backward. Allow a temporary BF16 copy of
O in the tuning budget if there is room. Keep MXFP8 projection gradients
experimental. They missed our gradient screen and gave less than 1% in
the paired block measurements.

## Full-block profile

Each measurement covers four blocks, including residuals, norm,
projections, attention and gated MLP. Each step uses 16,384 packed tokens,
checkpointed projection inputs, a fused residual, combined QKV and
prequantized MXFP8 MLP with saved MXFP8 gates. Images use 16 sequences
of 256–2,304 tokens, MHA D64 and width 512. Text uses eight sequences of
512–4,096 tokens, causal 8:2 GQA D128 and width 1,024.

| Pack and O storage | Compiled forward ms | Compiled backward ms | Graph step ms | Live after forward MiB | Peak MiB |
|---|---:|---:|---:|---:|---:|
| Images BF16 | 2.321 | 6.196 | 8.386 | 413 | 505.65 |
| Images MXFP8 | 2.086 | 6.835 | 8.808 | 382 | 474.65 |
| Text MXFP8 | 4.886 | 15.912 | 20.745 | 655 | 841.84 |

Medians of 24 warmed observations. Forward and backward split events
and manual graph replay are separate measurements. Memory is incremental
allocated memory above the warmed model. Separate processes and different
GPUs make these profiles diagnostic. Use the paired runs below for speed.

The profiler recorded three additional graph replays. On images with MXFP8
O, attention backward took 1.931 ms across four calls, the BF16 output
weight gradient with repeated O decoding took 1.075 ms and the prequantized
GLU derivative kernel took 0.675 ms. The native output projection itself
took 0.094 ms. On text the corresponding totals were 3.789, 1.996, 2.279
and 0.264 ms. Concurrent streams overlap, so kernel totals can exceed
elapsed step time. The dW cost motivated the projection experiment.

## Projection gradients

Within each row the baseline uses BF16 projection backward. The candidate
packs dY along both reduction axes, packs the current weight, and produces
square-scaled dO, the softmax correction, zeroed FP32 dQ and the transposed
O operand for dW. Row-scaled O requires re-encoding along tokens. Square
O reuses its bytes and exponents. dW uses FP32 partials and reduction.
Both schedules can choose separate or combined projections. Each arm ran
a fresh quick calibration on the first block with the same budget and
one dense O of optional scratch. The baseline selected combined QKV with
one BF16 restore and the experimental path selected combined QKV.

| Image O | BF16 backward ms | MXFP8 backward ms | Paired ratio | Largest gradient relative L2 |
|---|---:|---:|---:|---:|
| Row | 8.149 | 8.137 | 1.002× | 12.45% |
| Square | 8.160 | 8.123 | 1.005× | 11.54% |

These are full graph step medians. A and B ran on the same GPU in
`ABBABAAB`, `BAABABBA`, `BAABABBA`, `ABBABAAB` order with four seconds
between groups. Each arm has 16 observations. Ratios use the reciprocal
median of the four group B/A median-time ratios. Both retained 382 MiB.
Peak allocations rose from 474.6 to 477.3 MiB. Outputs matched exactly,
but the last layer's learned query gain exceeded the 10% gradient screen
in both cases. The benchmark saves timings and exits with a failure to
keep those diagnostics out of qualified performance claims.

## Matched masked-byte training

The 151,299,472-parameter encoder used 18 layers, width 1,024, MHA D64,
GELU-gated width 2,048, RoPE and Q/K normalization. All runs used identical
initial weights, FP32 residuals, norms, master parameters and AdamW states,
BF16 projection inputs, peak learning rate 0.0003, and gradient clipping
at 1. Each run saw 16,777,216 packed FineWeb byte positions including
4,531,379 training targets. The stream digests, initial parameter hash and
validation hash match. Each validation used 32 fixed batches and 78,821
masked targets. Lower bits per masked byte are better.

| Recipe | Step 0 | 256 | 512 | 768 | 1,024 | Final accuracy | Peak allocated MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 8.490 | 2.274 | 1.598 | 1.322 | 1.081 | 77.84% | 10,964 |
| MXFP8 stack | 8.534 | 2.290 | 1.608 | 1.313 | 1.077 | 77.96% | 6,239 |
| MXFP8 stack and MXFP8 projection backward | 8.534 | 2.280 | 1.639 | 1.347 | 1.097 | 77.57% | 6,239 |

BF16 uses dense prologue outputs, RTX BF16 attention, separate projections
and a BF16 gated MLP. The MXFP8 stack combines BF16 QKV projections,
reconstructs Q/K from MXFP8, uses native row-scaled O with an MXFP8 output
product, and saves MXFP8 gated activations. The last two arms differ only
in projection backward. The 43.1% lower peak applies to this entire recipe.
All three finished with finite parameters and optimizer tensors. Median
pre-clip gradient norms were 0.856, 0.850 and 0.861. The 99th percentiles
were 13.70, 13.16 and 15.25.

This is a one-seed, 1,024-step pilot. It leaves long-run convergence and
other tasks open. The pilot kept metrics only and did not score the reserved
holdout. Training ran on two GPUs, so the recorded elapsed times are for
provenance only.

## Frozen inference

[API and cache lifetime](../flash_attention.md#projected-inference-with-cached-kv).
Both sides use the same random weights, BF16 combined input projections,
MXFP8 attention and native MXFP8 O. Width is 1,024. Timing follows the
four-group ordering above. These are attention sublayer results.

| Workload | Reference µs | Prepared µs | Paired speedup | Relative L2 |
|---|---:|---:|---:|---:|
| Packed image self-attention MHA D64 | 422.2 | 418.0 | 1.01× | 0 |
| Cross-attention MHA D64, 16 × 128 queries against the image pack | 252.3 | 78.0 | 3.26× | 0 |
| Causal 8:2 GQA D128, four 2,048-token prompts, 16 appends | 350.2 | 174.0 | 2.02× | 3.80% median |

The first two rows use warmed CUDA graph replay. A regular module builds
weights and computes K/V on each call. The snapshot prepares weights once
(118 µs self, 110 µs cross) and the cross path also encodes the 16,384
memory tokens once (202 µs and 16.5 MiB including scales and offsets).
These one-time medians are synchronized host time, separate from replay.
The largest benefit requires multiple queries over unchanged memory.

The last row compares two eager calls using the same prepared weights.
The reference repeats full-prefix evaluation on contiguous inputs and
extracts the last output. The candidate appends one token per sequence.
Timings include host dispatch, measured with synchronization around each
16-step loop and divided by 16. Prefill plus allocating and populating
the cache took 373 µs separately. This comparison measures the benefit
of skipping prefix recomputation. It does not compare against a dedicated
BF16 decode kernel.

The cache keeps prefill squares fixed and uses independent scales on
append. The Triton kernel reduces 128-key tiles then combines FP32 softmax
partials. Full-prefix evaluation can change the last square and uses MXFP8
probability operands. Maximum relative L2 against it was 4.01% across the
16 appends. Tests also compare attention on the actual cached data with
an independent FP32 softmax reference. Quality on trained models and
long autoregressive generations remains unmeasured for this decode path.

## Reproduction

Run each command with one visible SM120 GPU. The training script expects
the local FineWeb byte corpus. Its SHA-256 and the recipe are in the attached
results. Both projection comparison commands write their diagnostic JSON
before failing the gradient screen on this workload.

```bash
profile=(python -m benchmarks.profile_transformer_stack --depth 4 --checkpoint-projection
         --fuse-residual --attention-plan combined_qkv --save mxfp8 --prequant --kernel-profile)
"${profile[@]}" --pack images --output stack.json
"${profile[@]}" --pack images --output-storage mxfp8 --output mxstack.json
"${profile[@]}" --pack text --causal --kv 2 --d 128 --output-storage mxfp8 --output text.json
"${profile[@]}" --pack images --calibrate --compare mx-backward --output-storage mxfp8 --output mxfp8.json
"${profile[@]}" --pack images --calibrate --compare mx-backward --output-storage mxfp8_square --output mxfp8_square.json
for arm in bf16 stack stack_fused
do
    python -m benchmarks.train_attention_convergence --output train --steps 1024 --interval 256 --pilot --arm "$arm"
done
python -m benchmarks.report_attention_convergence train --stacks
python -m benchmarks.bench_prepared_attention --output inference.json
```
