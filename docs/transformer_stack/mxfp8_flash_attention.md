# Packed MXFP8 training with caller-owned projections

19 December 2026 · based on RTX `9ecfce2` · two RTX 5090s · Torch 2.14.1+cu132

[API and examples](../flash_attention.md#packed-mxfp8-training-with-your-projections) · [Benchmark](../../benchmarks/review_training_paths.py) · [Samples, plans, kernel timings and errors](mxfp8_flash_attention.json.gz)

**For packed image encoders using MHA64**, replacing only the attention
call with `rtx.mxfp8_flash_attention` sped up the attention forward and
backward by 1.24×. Including the four projections, Q/K RMSNorm, gain and
RoPE gave 1.14×. Use this path if you want to keep those operations under
your control and can accept quantized gradients. The existing fused
projection API remains available.

## Forward and backward together

Both sides receive identical BF16 inputs and output gradients within
each comparison. A uses `rtx.flash_attention` with the quick tuner.
B uses the default square-scaled panel schedule without a search.
Standalone measurements include packing Q/K/V, returning BF16 O, taking
external dO, and returning BF16 dQ/dK/dV. The compiled sublayer adds
the same model operations on both sides and computes all parameter and
input gradients. Times are medians in milliseconds, BF16 → MXFP8.

| Workload | Standalone ms | Speedup | Compiled sublayer ms | Speedup |
|---|---:|---:|---:|---:|
| Bidirectional images MHA64 | 0.831 → 0.675 | 1.24× | 1.467 → 1.289 | 1.14× |
| Bidirectional images MHA128 | 1.678 → 1.295 | 1.30× | 3.890 → 3.479 | 1.12× |
| Causal text GQA64 | 0.913 → 0.686 | 1.33× | 1.356 → 1.095 | 1.24× |
| Causal text GQA128 | 1.867 → 1.338 | 1.39× | 3.285 → 2.703 | 1.22× |
| Bidirectional cross-attention MHA64 | 0.194 → 0.167 | 1.15× | 0.601 → 0.566 | 1.06× |

Images use 16 slots of 256–2,304 tokens. Text uses eight slots of
512–4,096 tokens. Each totals 16,384 tokens. Cross-attention pairs 256
queries per slot with the image pack. All workloads have eight query
heads. GQA uses two KV heads.

## Memory and packing

The standalone comparison keeps the original BF16 inputs alive in both
arms. MXFP8 adds three packed inputs, their scales and backward workspace.
In the compiled sublayer, intermediate BF16 tensors can expire earlier.
Peak here is the increase in allocated bytes above the warmed baseline
during capture and first replay. It excludes preexisting inputs, parameters
and optimizer state. Compare within each column.

| Workload | Standalone MiB | Compiled sublayer MiB | Q/K/V pack µs | dO preparation µs | dQ cast µs |
|---|---:|---:|---:|---:|---:|
| Images MHA64 | 99.7 → 121.8 | 212.7 → 148.0 | 42.1 | 28.5 | 7.6 |
| Images MHA128 | 195.7 → 242.5 | 420.7 → 294.5 | 90.7 | 78.9 | 38.8 |
| Text GQA64 | 91.2 → 94.1 | 167.8 → 123.2 | 21.0 | 26.6 | 7.2 |
| Text GQA128 | 183.5 → 186.8 | 336.1 → 245.4 | 46.7 | 77.8 | 49.0 |
| Cross MHA64 | 50.6 → 66.8 | 115.2 → 86.1 | 23.9 | 5.0 | 2.5 |

Kernel times are per standalone replay from three separate profiler
replays. Forward writes BF16 O directly. A single kernel packs dO, forms
the softmax correction from the decoded dO and O, and clears FP32 dQ.
The attention backward itself took 482 µs on images MHA64. The short
cross-attention workload spent about 29 µs on Q/K/V and dO preparation
against 93 µs on the main backward. This helps explain why it benefits
less.

## Numerical differences

Relative L2 differences from tuned BF16 on synthetic inputs, in percent.
The last column includes input, projection, normalization and gain gradients.

| Workload | O | dQ | dK | dV | Largest sublayer gradient difference |
|---|---:|---:|---:|---:|---:|
| Images MHA64 | 5.34 | 6.79 | 6.71 | 5.47 | 8.02 |
| Images MHA128 | 5.24 | 6.64 | 6.60 | 5.40 | 11.01 |
| Text GQA64 | 4.79 | 6.54 | 6.52 | 5.12 | 6.91 |
| Text GQA128 | 4.70 | 6.43 | 6.38 | 4.97 | 8.85 |
| Cross MHA64 | 5.28 | 6.75 | 6.67 | 5.48 | 10.57 |

The [tests](../../tests/test_mxfp8_flash_attention.py) separately compare
small packs against an FP32 reference, including unequal lengths, empty
slots, both masks, both head widths and both KV head counts. They also
exercise compiled CUDA graph replay with changing offsets, checkpointing
and two AdamW updates. Training convergence remains unmeasured for this API.

## Reproduce

Run from the repository root. The two commands can run sequentially on a
single GPU by using the same visible device for each.

```bash
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.review_training_paths --output /tmp/rtx-standalone \
  unprojected-images unprojected-images128 unprojected-text64 unprojected-text unprojected-cross
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.review_training_paths --output /tmp/rtx-sublayer \
  panels-images panels-images128 panels-text64 panels-text panels-cross
```

Each pair runs on a single GPU using warmed CUDA graphs. The sublayer
uses fullgraph Inductor with maximum autotuning. Setup and compilation
are outside timing. Each arm has 16 CUDA event samples across
`ABBABAAB`, `BAABABBA`, `BAABABBA`, `ABBABAAB` with four seconds between
groups. Speedup is the reciprocal of the median group B/A ratio. All
groups favored MXFP8. Several records flag timing variation. Standalone
cross-attention had the largest spread at 1.12–1.19×. The archive
includes p50, p95 and p99. Tail estimates from 16 samples are descriptive.
These are attention training timings and exclude the MLP, optimizer and
data loading.
