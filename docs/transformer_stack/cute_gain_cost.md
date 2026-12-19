# K correction cost and CuTe saved-state kernels

19 December 2026 · two HOME RTX 5090s · Torch 2.14.1+cu132 · CUDA 13.2
· CuTe DSL 4.7.0 · working tree based on `9ecfce2`

[Timing groups, schedules, numerical checks, source hashes and sanitizer summaries](cute_gain_cost.json.gz)

## Direct cost of fitting K

**Budget about 2% for packed images with MHA64.** Across eight synthetic
workloads the median added latency was 1.19%. The largest repeatable cost
was 3–4% at 4096 tokens with MHA64. These are private CuTe measurements.
The [previous table](cute_tuning.md) compared different backends at fixed
precision. Here both arms use the same CuTe plan and change only the fit.

| Pack | Attention | Plain µs | K fit µs | Cost | Repeat cost |
|---|---|---:|---:|---:|---:|
| 16 images | Bidi MHA64 | 419.9 | 427.9 | +1.94% | +2.23% |
| 16 images | Bidi MHA128 | 823.0 | 833.2 | +1.19% | |
| 32 × 512 | Bidi MHA64 | 345.9 | 356.2 | +3.01% | +1.74% |
| 32 × 512 | Bidi MHA128 | 732.9 | 737.6 | +0.71% | |
| 4 × 4096 | Bidi MHA64 | 1619.3 | 1670.6 | +3.17% | +3.77% |
| 4 × 4096 | Bidi MHA128 | 2882.3 | 2905.0 | +1.18% | |
| 12 mixed | Causal GQA64 | 548.5 | 551.7 | +0.57% | |
| 12 mixed | Causal GQA128 | 1038.1 | 1046.7 | +0.74% | |

Each pair ran on one device. The graph includes the BF16 QKV views,
RMSNorm, split-half RoPE, learned query scale, packing, attention,
dO preparation, backward, inverse prologue and parameter gradients.
Projection GEMMs, JIT and optimizer work are outside the graph. All cases
use eight query heads and either eight or two KV heads. The pack of 12,264
image tokens repeats 196, 256, 400, 576, 784, 1024, 1296 and 1600 twice.

The four groups were `ABBABAAB`, `BAABABBA`, `BAABABBA`, `ABBABAAB` with
four seconds between groups, 16 samples per arm and 12 replays per sample.
Times are arm medians. Cost uses the median group ratio of fit time to plain
time. Both 4096-token cases flagged timing variation. All groups still
favored plain. The repeat column uses fresh captures of the same inputs.
One additional CLI run with shared input storage measured +0.11% for
packed MHA64. The CLI uses the median of individual paired ratios.
The two grouped results are the basis for the 2% estimate.

### Why it costs less

K packing already computes the fit from the in-register input and decoded
payload. The CuTe forward kernel now issues gain loads before the wait
for staged K/V. Each lane fetches two gains per 64-token tile, then warp
shuffles distribute the factors to the score fragments. D64 holds the
pair in a single register as FP16 bits. D128 expands them to FP32 earlier.
The multiply remains in FP32 after QK. This gives the scheduler independent
work to overlap. Timing alone cannot establish how much overlapped with MMA.

With K correction enabled in both arms, replacing direct loads reduced
packed-image attention forward latency by 2.17% at D64 and 3.93% at D128.
Both forward comparisons had timing variation and produced identical
outputs and softmax statistics. Complete training calls improved by 1.70%
and 0.67%, respectively. Direct loads remain available to the private tuner
only for policies using gain. The largest relative L2 error across the
grouped fit runs was 0.067% versus Triton with the same correction.
See the [numerical study](bidi_gain.md) for accuracy versus other policies.

```bash
python -m benchmarks.study_cute_panels /tmp/k-cost.json --compare gain --case images --width 64
python -m benchmarks.study_cute_panels /tmp/gqa-cost.json --compare gain --case mixed --width 128 --kv 2 --causal
```

## Saved activations outside attention

The GLU product, BF16 and packed derivatives, unpacking, MLP dW operand
preparation, expert reblocking, route preparation and expert derivative
now use CuTe. The product operators retain their public caller interfaces
and have explicit fake registrations. The kernels keep BF16 decoding before
the derivative or change of block axis. Aligned paths use vector PTX.
Eight lanes share a block scale in the transposed path, with a shared tile
for exchanging rows and columns. Each expert owns its own padded extent.
The SiTU path uses the same FP32 hardware tanh approximation as the CuTe
NVFP4 SiTU kernel. The older standalone path used libdevice tanh.

| Captured forward and backward | Previous Triton helpers µs | CuTe helpers µs | Change |
|---|---:|---:|---:|
| MLP, 16,384 tokens, D512 H1536, overlapping dW | 1284.7 | 1283.2 | −0.12% |
| Routed experts, 16,384 tokens, D512, 36 × H128, top-6 | 1996.8 | 2005.9 | +0.47% |

These comparisons used eight replays per sample and the same four groups
as above. Both are within the 2% timing tolerance. All returned outputs
and gradients matched exactly. The MLP used prequantized projections,
saved MXFP8 products and verified dW reblock dispatch. The expert test
used saved MXFP8 gate/up, a multiple-of-32 physical capacity and fixed
balanced routes. Router selection, the shared branch and the optimizer
are excluded.

The isolated screen below used ten replays per sample without gaps. It
used MLP width 1536 and dY width 768, and the same expert geometry with
capacity rounded to 128. These are diagnostic timings.

| Operation | Triton µs | CuTe µs |
|---|---:|---:|
| Packed SiLU product | 114.53 | 113.24 |
| BF16-input derivative | 163.10 | 161.94 |
| Packed-input derivative | 135.38 | 135.14 |
| Decode | 24.81 | 16.88 |
| Dense dW reblock | 38.93 | 41.17 |
| Expert reblock | 16.42 | 16.48 |
| Routed dY and X preparation | 166.79 | 170.07 |
| Expert derivative | 83.02 | 84.27 |

The dense reblock still costs an extra 2.24 µs in isolation. The BF16-input
derivative differed at about 4.75 elements per million. The other isolated
outputs matched byte for byte. Numerical and compiler tests covered ragged
and misaligned inputs, both scale layouts, saved BF16 and MXFP8, changed
graph inputs, fullgraph execution and gradients. Compute Sanitizer reported
no memory errors, race hazards or synchronization errors in the focused runs.

The repository still contains 83 Triton JIT definitions including helpers
in 14 attention-related files. These cover Q/K prologue variants, ordinary
packed gradients and sinks, public MXFP8 attention, decode, KV packing,
output projection, and reference paths. The archive lists the files.
Public attention dispatch is unchanged. No convergence run was repeated.
