# Sparse SiTU stabilization study

[Dashboard](index.html) · [Matched seed results](matched.csv) · [Three-seed summary](summary.csv) · [Training source hashes](source.sha256)

**Complete.** The audit matched all 126 endpoints, 42 seed triplets and 882 evaluations. None of the six changes to the RMSNorm, QK-normalized, no-sink model consistently reduced the NVFP4 penalty across optimizers. The [five-model study](../matrix/README.md) keeps that starting architecture.

The question is whether each intervention reduces the **extra loss from NVFP4**. A change that improves both precisions equally can still be a good model choice. It provides no evidence of a precision-specific effect.

## RMSNorm controls

These 18 fresh runs use three matched seeds per cell. Native held-out loss is in nats per byte. Accuracy is percent. Rate is the three-seed mean of each run's median steady training rate in thousands of targets per second. Memory is peak allocated GiB.

| Optimizer | Precision | Loss | Accuracy | Rate | Memory | Clipped steps |
|---|---|---:|---:|---:|---:|---:|
| AdamW | BF16 | 1.00969 | 69.369 | 302.0 | 3.66 | 11.9% |
| AdamW | MXFP8 | 1.01052 | 69.237 | 395.0 | 3.54 | 11.4% |
| AdamW | NVFP4 | 1.01129 | 69.237 | 430.7 | 2.94 | 11.8% |
| Muon + AdamW | BF16 | 0.90161 | 72.336 | 239.3 | 3.36 | 99.4% |
| Muon + AdamW | MXFP8 | 0.90420 | 72.217 | 293.2 | 3.24 | 99.3% |
| Muon + AdamW | NVFP4 | 0.92124 | 71.760 | 312.4 | 2.63 | 98.1% |

AdamW's NVFP4 minus MXFP8 loss gaps were −0.00117, +0.00438 and −0.00089 nats. Muon's were +0.01793, +0.01597 and +0.01723. For Muon, the mean gap changed from +0.01704 to +0.01358 on common BF16 readout. Most of the gap persisted even after removing quantization at evaluation. Both Muon precisions clipped on almost every step. The [earlier clipping study](../clipping/README.md) tested the effect of relaxing that threshold.

## Prenorm results

All four configurations below have three complete paired seeds in all three precisions with each optimizer. Each gap is NVFP4 minus MXFP8 held-out loss. The interaction is the difference between that gap and the gap under RMSNorm, before rounding.

| Optimizer | Prenorm | BF16 | MXFP8 | NVFP4 | NVFP4 accuracy | Gap | Interaction |
|---|---|---:|---:|---:|---:|---:|---:|
| AdamW | RMSNorm | 1.00969 | 1.01052 | 1.01129 | 69.24% | +0.00078 | — |
| AdamW | TanhNorm | 1.01195 | 1.00943 | 1.01671 | 69.10% | +0.00728 | +0.00651 |
| AdamW | DyT | 0.99850 | 1.00123 | 1.00614 | 69.28% | +0.00491 | +0.00413 |
| AdamW | Derf | 0.99731 | 0.99996 | 1.00473 | 69.44% | +0.00477 | +0.00399 |
| Muon + AdamW | RMSNorm | 0.90161 | 0.90420 | 0.92124 | 71.76% | +0.01704 | — |
| Muon + AdamW | TanhNorm | 0.90179 | 0.90496 | 0.92179 | 71.82% | +0.01684 | −0.00021 |
| Muon + AdamW | DyT | 0.90769 | 0.91012 | 0.92982 | 71.50% | +0.01969 | +0.00265 |
| Muon + AdamW | Derf | 0.91121 | 0.91382 | 0.93289 | 71.36% | +0.01907 | +0.00202 |

Derf and DyT lowered AdamW loss in every precision. MXFP8 improved more than NVFP4. With Muon the lowest NVFP4 loss came from RMSNorm, while TanhNorm was close. TanhNorm's small change in the native Muon gap reverses sign on common BF16 readout (+0.01408 versus +0.01358). None of the three replacements shows a consistent reduction in the NVFP4 penalty.

## Removing QK normalization

With RMS prenorm, removing QK normalization increased absolute held-out loss for all three precisions with each optimizer. These means include all three seeds per arm.

| Optimizer | BF16 | MXFP8 | NVFP4 | NVFP4 accuracy | Gap vs MXFP8 | Interaction |
|---|---:|---:|---:|---:|---:|---:|
| AdamW | 1.01530 | 1.01408 | 1.02040 | 68.82% | +0.00632 | +0.00555 |
| Muon + AdamW | 0.96719 | 0.96952 | 0.98331 | 69.87% | +0.01379 | −0.00325 |

The Muon gap narrowed because MXFP8 lost slightly more quality than NVFP4. NVFP4 itself lost 0.06207 nats and 1.89 accuracy points relative to the QK-normalized control. Keep QK normalization in the next matched comparison.

## Design

Train the 81.9M sparse causal decoder on 4,915,200 TinyStories byte targets per run. Use 600 updates at batch 16 and sequence length 512. Every 100 steps evaluate the same disjoint 131,072 targets in the training precision, then repeat evaluation with BF16 expert layers and projections. Compare the 600-step endpoint. No best-checkpoint selection. All three seeds use identical data order. Vary initialization across seeds 711, 712 and 713.

The six D768 blocks use H64 attention heads, RoPE, 32 H128 routed experts at top four and a shared H768 SiTU expert. The balancing pool spans all 8192 local tokens. It can couple different positions, so this is a training test only. Keep the attention core, embeddings, router and tied head unchanged. Switch QKV and O plus shared and routed SiTU together. Use BF16, full MXFP8 or the NVFP4 fixed-scale projection recipe with dynamically scaled SiTU and MS-EDEN backward. The cast-and-reuse experiment is separate. This study uses one microbatch per update and the ordinary FP32 master copy.

| Setting | Change from RMSNorm |
|---|---|
| RMSNorm | Two RMS prenorms in each block, QK normalization enabled, no sink |
| TanhNorm | Both prenorms use affine times x times tanh(r) / r, with r equal to per-token RMS and unit ratio at zero |
| DyT | Replace both prenorms with a learned scalar slope, tanh and channel affine |
| Derf | Replace both prenorms with a learned scalar slope and shift, erf and channel affine |
| RMS, no QK norm | Disable only QK normalization |
| RMS + sink | Add a fixed zero logit and zero value visible to each causal query |
| Affine only | Retain the two channel gains without prenorm reduction or nonlinearity |

All arms retain the existing post-sublayer normalization. One factor changes at a time. Neither expanded model interactions nor longer training are established by this screen.

GPU 0 runs AdamW. GPU 1 runs Muon for separate Q, K, V, O and shared and per-expert gate, up and down matrices, with AdamW elsewhere. Muon uses five Newton–Schulz iterations, Nesterov momentum 0.95 and AdamW RMS matching. Both use FP32 masters, learning rate 0.0003, global clipping at 1 and weight decay 0.1. AdamW betas are 0.9 and 0.95. Compare throughput within an optimizer only. Training rates exclude evaluation, compilation and the first 100 updates. These sequential training times supplement the separate interleaved GPU benchmarks.

## Interpretation

For reference R equal to MXFP8 or BF16 and each matched seed, compute

```text
gap(setting) = loss(NVFP4, setting) − loss(R, setting)
interaction(setting) = gap(setting) − gap(RMSNorm)
```

A negative interaction means the loss comparison moved in NVFP4's favor. Check absolute held-out quality and accuracy as well. The same calculation on the common BF16 readout indicates whether a difference persists when forward quantization is removed for evaluation. The study records gradient norms and clipping across training. The final input ranges are held-out probes only. They do not measure training-time scale underflow, outliers at every step or update direction.

The audit rejects differing initial hashes, initial common readouts, data splits, unexpected shape, recipe changes and invalid trajectories. Seed-level comparisons require all three precisions and their RMS controls to be complete. Means require all three paired seeds. Standard deviations and counts are descriptive. There are too few seeds and too many comparisons for a parity or superiority claim.

## Affine-only prenorm control

Keeping channel gains while removing the two prenorm reductions in each block gave AdamW a slightly better absolute loss in all three formats. Muon lost quality in all three. The NVFP4 gap widened in both. Post-sublayer normalization remained in place.

| Optimizer | BF16 | MXFP8 | NVFP4 | NVFP4 accuracy | Gap vs MXFP8 | Interaction |
|---|---:|---:|---:|---:|---:|---:|
| AdamW | 0.99947 | 1.00830 | 1.00951 | 69.34% | +0.00121 | +0.00044 |
| Muon + AdamW | 0.90317 | 0.90597 | 0.92600 | 71.65% | +0.02003 | +0.00299 |

## Repeatability check

The Muon runner was interrupted during NVFP4 TanhNorm seed 711. Its [partial result](repeats/muon-711-tanhnorm-interrupted.json) is excluded from aggregates. The [restart](sparse/muon/tanhnorm/fixed-711.json) began from initialization. Metadata, hashes and both step-zero readouts match. Native validation loss changed by +0.00138 nats at step 100 and −0.00124 at step 200 across the two attempts. Matching the seed and data does not establish bitwise training replay. This one partial repeat cannot estimate the variance of all 600-step endpoints. The isolated weight-cast bitwise checks use a different benchmark.

## Attention sink

The fixed zero-logit, zero-value sink slightly widened the native precision gap with both optimizers. All three seeds finished for each precision. The common BF16 readout gaps were +0.00019 nats with AdamW and +0.01634 nats with Muon. A learned sink was outside this comparison.

| Optimizer | BF16 | MXFP8 | NVFP4 | NVFP4 accuracy | Gap vs MXFP8 | Interaction |
|---|---:|---:|---:|---:|---:|---:|
| AdamW | 1.01437 | 1.01130 | 1.01392 | 69.16% | +0.00262 | +0.00184 |
| Muon + AdamW | 0.90162 | 0.90274 | 0.92256 | 71.73% | +0.01982 | +0.00277 |

## Reproduction

The five-model study generalized the harness and exposed an additional scatter schedule. To reproduce the exact source hashes in a **separate copy** of this checkout, apply [the reverse patch](original.patch) there with `git apply docs/nvfp4_goal/stabilization/original.patch`. Then verify `sha256sum -c docs/nvfp4_goal/stabilization/source.sha256` before running the original comparison.

Use a fresh output path. Run the first two commands in separate terminals and the third to generate a standalone dashboard. While training, the report process rewrites the snapshot every 20 seconds. The local page reloads every 30 seconds. The process stops after 126 completions or 15 minutes without new evaluations. Omit the follow option for a single snapshot.

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=5 python -m benchmarks.run_sparse_stabilization "$out"
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=5 python -m benchmarks.run_sparse_stabilization "$out" --muon
python -m benchmarks.report_sparse_stabilization "$out" --follow
```

A restarted runner skips 600-step records and restarts unfinished seeds from initialization. Use an existing folder only with the same recipe, sources and data. A saved evaluation is not an optimizer checkpoint.
