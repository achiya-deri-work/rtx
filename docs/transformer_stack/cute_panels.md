# CuTe DSL for packed MXFP8 training

The [compiler and scheduling follow-up](cute_tuning.md) supersedes the
kernel timings below. The training results here remain the earlier study.

19 December 2026 · two HOME RTX 5090s · CUDA 13.2 · Torch 2.14.1+cu132 · CuTe DSL 4.7.0
· working tree based on `9ecfce2`

[Paired timings, stage screen, tuning decisions, checks and source hashes](cute_panels.json.gz)

**The largest gain came from grouping more keys into each dQ update.**
For 16 packed images with bidirectional MHA64, swapping only the attention
backward kernel saved 10.1% of attention training time with ordinary MXFP8,
11.5% with a per-token K fit and 18.8% with QK fits. The 32 × 512 workload
regressed. The implementation and the tuner are private. Public defaults
are unchanged.

## Matched forward and backward

Each graph starts with interleaved BF16 QKV views and includes RMSNorm,
compact split-half RoPE, learned Q scale, square packing, attention,
dO preparation, attention backward, inverse prologue and parameter gradients.
The inputs use random BF16 values and synthetic positions. Timings exclude
JIT compilation, projection GEMMs, the rest of the model and the optimizer.

The speedup in each column uses its own Triton control with the same
correction policy on the same GPU. The hybrid changes only attention backward.
The native variant uses CuTe throughout the custom kernels, including the
prologue and its gradient. Both use the same PyTorch partial-gradient sum.
Higher is faster.

| Workload | Fit | Native | Hybrid | Hybrid pair, Triton → candidate µs |
|---|---|---:|---:|---:|
| 16 packed images, MHA64 | None | 1.093× | 1.113× | 498.5 → 448.4 |
| 16 packed images, MHA64 | K | 1.116× | 1.130× | 502.7 → 444.2 |
| 16 packed images, MHA64 | QK | 1.177× | 1.232× | 583.7 → 474.0 |
| 4 × 4096, MHA64 | K | 1.081× | 1.111× | 1879.2 → 1696.9 |
| 12 mixed sequences, causal GQA64 | K | 1.197× | 1.208× | 680.4 → 563.1 |
| 32 × 512, MHA64 | K | 0.856× | 0.909× | 370.5 → 407.2 |
| 16 packed images, MHA128 | K | 1.008× | 0.931× | 1057.0 → 1134.4 |

MHA uses 8 heads and GQA uses 8 query heads and 2 KV heads. All MHA cases
are bidirectional. The image batch repeats lengths
`196, 256, 400, 576, 784, 1024, 1296, 1600` twice for 12,264 tokens.
The causal batch has 16,384 tokens with a maximum of 4096.

The order was `ABBABAAB`, `BAABABBA`, `BAABABBA`, `ABBABAAB` with four seconds
between groups, 12 CUDA graph replays per sample and 16 samples per arm.
Ratios use the reciprocal median of group latency ratios. The 512 hybrid
follow-up used the repository paired harness with its median of sample ratios.
The 4096 controls showed timing variation above 2%. All four groups agreed
on the speedup direction. The D128 native result falls inside a 2% margin.
The recorded hashes identify the measured code and the final formatted files
separately. Final checks included a repeat of the packed-image screen.

## What correction still costs

A separate paired test held the hybrid schedule and inputs fixed and changed
only the fit. Each number is extra attention training time relative to no fit.

| Workload | K | QK |
|---|---:|---:|
| 16 packed images, MHA64 | +2.35% | +5.15% |
| 4 × 4096, MHA64 | +4.29% | +7.97% |

Both arms of the long comparison showed timing variation. All four groups
had positive cost. Absolute times from the two GPUs are not interchangeable.

Two earlier 16,384-step runs from scratch completed during this work.
They used the Triton K fit on the [bidirectional training recipe](bidi_gain.md).
Native validation bits per target were as follows, with lower values preferred.

| Seed | BF16 | MXFP8 | MXFP8 with K fit |
|---|---:|---:|---:|
| 923 | 0.44912 | 0.44866 | 0.45552 |
| 927 | 0.44127 | 0.44966 | 0.44664 |

The fit won one seed and lost one. The earlier 512-step continuation benefit
did not consistently carry over. These runs provide no convergence evidence
for the new CuTe implementation.

## Implementation and qualification

[Device kernels](../../rtx/kernels/mx_attention_cute.py) use vectorized
loads and stores, swizzled shared memory, staged 16-byte asynchronous copies,
native block-scaled E4M3 MMA and SM120 8-bit transposed matrix loads.
The forward pass maintains online FP32 softmax statistics across 64 keys
and rounds the exponentials only for PV. In backward, pairs of warps
share the peak for a 32 × 32 dS square. Both gradient products use the
same rounded dS. Eight warps can combine 128 keys before writing FP32
dQ atomics. GQA reduces dK and dV in FP32. No attention matrix or
second transposed payload is stored in global memory.

In the final image screen, Triton versus CuTe took 22.5 versus 24.6 µs
for QKV preparation, 100.3 versus 107.3 µs for forward, 349.7 versus
301.9 µs for backward including the same Triton dO preparation, and
39.1 versus 36.9 µs for inverse prologue. These separate stage measurements
do not sum to a paired graph measurement.

The largest observed relative L2 difference across paired outputs, Q/K/V
gradients and affine and log-scale gradients was 0.137% for native and
0.009% for hybrid against the same-policy Triton reference. These are
implementation comparisons. Both arms use MXFP8. The test suite covers
empty segments, nonaligned tails, strided QKV and dO, zero squares, GQA,
both widths, opcheck, fullgraph replay and profile-specific cache hits.
Compute Sanitizer memcheck, racecheck and synccheck reported zero errors
on two QK-fit cases with lengths 33, 0 and 135. They covered bidirectional
MHA64 and causal GQA128. The initial 13.4.4 Python bindings produced
driver API version errors. The successful checks used isolated 13.2.0
bindings matching the driver.

## Reproduction

Run the [screen](../../benchmarks/study_cute_panels.py) on an idle SM120
GPU. Omit `--compare` to inspect individual candidates. Modes 0, 1 and 2 mean
ordinary square MXFP8, K fit and QK fit.

```bash
python -m benchmarks.study_cute_panels /tmp/images.json --case images --mode 1 --compare hybrid
python -m benchmarks.study_cute_panels /tmp/causal.json --case mixed --kv 2 --causal --compare native
python -m pytest -q tests/test_mxfp8_cute.py
```

The [private tuner](../../rtx/autotune/_cute_panels.py) evaluates the
whole training graph against the Triton control. It varies packing warp
counts, query rows per warp, K/V tile width, copy stages, dO packing
and reconstruction rows. The scheduler never chooses the fit policy.
On a four-trial check it selected hybrid for the images and 4 × 4096
and Triton for 32 × 512. All three cached plans replayed. Without host
profiles, selection is transient. Profiled runs key the cache on the
lengths, layout, policy, hardware and source versions.

```python
from rtx._mxfp8_cute import attention
from rtx.autotune._cute_panels import tune

tables = (affine, log_gain, sin, cos)
plan = tune(q, k, v, cu, bound, mode=1, tables=tables, workload_samples=[lengths])
out = attention(q, k, v, cu, bound, mode=1, tables=tables, plan=plan)
```

Prepare the plan before compilation and CUDA graph capture. Omit tables
for post-RoPE BF16 inputs. Use contiguous FP32 tables and fixed compact
rotations. As in the existing reconstruction path, affine weights must
be nonzero and each RoPE pair invertible. Misaligned pack inputs retain
the Triton fallback. This study covers packed self-attention training.
Decode, cross-attention, output projection and unrelated Triton kernels
remain separate.
