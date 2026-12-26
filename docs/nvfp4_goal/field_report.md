# NVFP4 training and inference on RTX 5090

25 December 2026 · HOME · Torch 2.15.0+cu132 · CuTe DSL 4.9

**Use NVFP4 when the training budget is time and there are enough tokens per update.** The ordinary E128 NVFP4 recipe reaches the MXFP8 endpoint loss and accuracy 10.3–13.8% sooner on the sampled validation grid. With a fixed number of tokens, MXFP8 leads in this comparison. Muon gives the best absolute loss in either precision. Three seeds and a single byte corpus limit transfer to other tasks.

## What was timed

The E128 model has 165,584,904 parameters across four D768 decoder blocks. Each block uses 12 heads of width 64, a shared H512 SiTU and 128 H128 SiTU experts with four routes per token. At 64 sequences of length 512 each expert receives 1,024 assignments. The routed matrices alone contain 151.0M parameters. Counting the selected experts and all other parameters gives about 19.3M active parameters per token. The optimizer updates the full bank.

The precision label covers QKV, O, shared SiTU and routed SiTU in both forward and backward. BF16 attention, RMS prenorm, QK normalization, FP32 RoPE tables, BF16 router projection with FP32 accumulation, and the optimizer policy are held fixed within each pair. Native evaluation uses the corresponding projection precision. Common BF16 evaluation also recomputes routing in FP32.

The ordinary [NVFP4Linear](../nvfp4_linear.md) contract still uses MXFP8 backward. The all-NVFP4 linears tested here are experimental. A [separate comparison](throughput.md) found that substituting the RTX MXFP8 attention core in both formats at sequence length 512 changed full-step time by less than 0.3% under matched determinism. Longer sequences need separate measurements.

### Which costs matter on the short model?

[Paired training and wall measurements](price_layout/library/README.md) use 16 timed windows per arm, each containing 100 complete updates. Four groups reverse the order with four-second gaps. Each optimizer has its own GPU. Compare within a row. The ratios use group medians, so dividing the mean times can give a slightly different answer.

| E128, seed 711 | Mean GPU ms/update MX → NV | GPU gain | Through host metrics | Through validation and logs | Wall groups ≥1.30× |
|---|---:|---:|---:|---:|---:|
| AdamW | 35.20 → 25.92 | 1.3583× | 1.3582× | 1.3345× | 4/4 |
| Muon + AdamW | 37.54 → 28.20 | 1.3255× | 1.3254× | 1.3040× | 3/4 |

The weakest Muon wall group was 1.29965×. Logging and host work add 13–14 μs per update. One common MXFP8 validation over 524,288 targets per 100 updates adds 1.84–1.87 ms per training step. This accounts for 99.3% of extra wall time. Inputs stay on the GPU and CUDA Graphs replay full updates. Cold compilation, data loading from storage and checkpoints are outside these clocks.

In a [separate logging test](published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/projection_rng/finish64/live/paired/shared_dx/output/matched/README.md), changing from one local flush per 25 updates to one every update moved NVFP4 Muon from 29.364 to 29.362 ms and AdamW from 26.691 to 26.702 ms. This used an earlier graph and a local file. A remote tracker or a durable disk sync could behave differently.

A [direct depth check](published_grid/model/batch/dx/banks/scale/README.md) on an earlier schedule doubled E128 from four blocks to eight. The complete-update ratio changed from 1.234× to 1.247×. Optimizer time grew from 7.20 to 14.36 ms along with the expert banks. The updated E128 timing above covers four blocks only.

The [16-layer D512 audit](tail/precision/batch/speed/thorough/update/native/README.md) shows how fixed optimizer work dilutes the gains. At 8K, NVFP4 forward and backward take 10.25 ms. Casting, clipping, optimization and refresh add 5.80 ms. At 32K those two parts take 41.50 ms and 6.00 ms. Post-backward work falls from 36% to 13% of the update.

| D512 tokens/update | MXFP8 ms | NVFP4 ms | F+B | Complete Muon update |
|---:|---:|---:|---:|---:|
| 8,192 | 19.63 | 16.08 | 1.348× | 1.221× |
| 16,384 | 32.79 | 24.96 | — | 1.313× |
| 32,768 | 63.95 | 47.51 | 1.396× | 1.347× |

The [latest D512 dense schedules](tail/precision/batch/speed/thorough/update/native/README.md) pass all nine selected cases. Each cell shows forward / backward. The [E32 dynamic expert](throughput.md) is included separately to show where token count matters. This expert is outside the dense decoder.

| D512 layer | 8K | 16K | 32K |
|---|---:|---:|---:|
| Prenorm and QKV | 1.604 / 1.356 | 1.527 / 1.665 | 1.389 / 1.570 |
| O | 1.457 / 2.180 | 1.564 / 2.531 | 1.733 / 2.429 |
| Prenorm and dense SiTU H1280 | 1.864 / 1.408 | 1.989 / 1.400 | 1.898 / 1.415 |
| E32 top-4 H128 | 1.259 / 1.238 | 1.469 / 1.770 | 1.819 / 1.756 |

## What transferred from kernels

The [dynamic scorecard](overview.md) charges both arms for preparing BF16 inputs. The routed rows start from fixed assignments and include combine and route gradients. They exclude routing and the shared expert. Thresholds are 1.35× in each direction for SiTU and 1.35× forward, 1.20× backward for attention projections. The geometric means give each shape equal weight.

| Family | F | B | Both targets met |
|---|---:|---:|---:|
| Dense SiTU | 1.742× | 1.506× | 7/8 |
| Routed SiTU | 1.401× | 1.595× | 6/10 |
| QKV and O | 1.482× | 1.379× | 11/12 |

At 8K or above, 16 of 18 shapes pass. The two misses are E32 and E128 with H128 at 8K. The [deferred transpose trial](dual_fit/README.md) shows why a warm-cache win can mislead. E128 forward passed eight of eight immediate-reuse groups and three of eight after a 256 MiB sweep. Including the optimizer, the change versus existing NVFP4 was below 0.6% and the two GPUs disagreed. Keep the existing two-layout pack.

The [training schedule search](training_tuning/README.md) selects different tile orders and preparation schedules by shape. The [E128 graph work](published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/projection_rng/README.md) generated rounding draws at their point of use. It preserved 23,368 overlapping training triplets exactly. [Routing](price_layout/library/README.md) writes scores in the order consumed by the selector. Its stage benchmark excludes Sinkhorn and repair. Both precision arms received this improvement. The fused pricing choice is available to the flat router autotuner. The best complete E128 trainer also depends on experimental Inductor rewrites and selected schedules.

## What the models learned

[Three paired seeds](published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/projection_rng/README.md) used matched initial weights, data order, validation and optimizer settings. Each seed contributes one mean across steps 2,600–3,000 or the corresponding measured GPU budgets. The endpoint saw 98.304M training targets. Each cell gives held-out nats per byte and next-byte accuracy. These earlier runs measured a training gain of 1.313× with Muon and 1.345× with AdamW. They are separate from the newer seed-711 timing replay.

| Optimizer | MXFP8 | NVFP4, equal tokens | NVFP4, equal training time |
|---|---:|---:|---:|
| Muon + AdamW | 0.576711 / 81.560% | 0.584976 / 81.322% | 0.562258 / 82.013% |
| AdamW | 0.620466 / 80.267% | 0.625566 / 80.117% | 0.597518 / 80.938% |

The native 3,000-step endpoint passes the frozen margins for AdamW and misses both for Muon. [Evaluating in MXFP8](published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/projection_rng/finish64/README.md) lowers Muon loss to 0.582148 and passes the endpoint checks. Moving the final 64 training updates to MXFP8 saves only another 0.000134 loss. Score the precision actually deployed.

- [Five-model sweep](matrix/README.md) covers 32M and 97M dense and 82M, 307M and 1.005B sparse models. At 600 updates all 15 Muon pairs favored MXFP8 for loss and accuracy. The early schedules and smaller batches predate the latest throughput work.
- [Factorial runs](factorial/README.md) changed attention projections and SiTU separately. Under Muon, both contributed to the gap at 3,000 updates in the 32M dense and 82M sparse cases.
- [Stabilization](precision_gap.md) supports 4/6 forward scales, stochastic MS-EDEN backward, RMS prenorm, QK norm, five Muon iterations and independent QKV heads. Keep O whole. More expensive V and O correction was useful diagnostically. Cheap rotations and norm changes have yet to reproduce it consistently.
- [Outer-scale cycling](scale_cycle/README.md) reduced the reconstruction error of an average of eight decodes. One decode per training step did not reproduce the benefit. [Independent row and column fits](directional/README.md) reduced the E128 fixed-token loss gap by 65.5% for AdamW and 10.1% for Muon. The new pack passed the mean improvement check for both optimizers. The Muon endpoint still falls outside both limits. [Compare the three seeds interactively](directional/index.html).

### What to retain in the recipe

In the [82M stabilization screen](stabilization/README.md), removing QK norm cost NVFP4 Muon 0.06207 nats and 1.89 accuracy points. DyT and Derf improved absolute AdamW loss across all formats but widened the gap against MXFP8. TanhNorm stayed close to RMSNorm with Muon. The fixed zero-valued attention sink widened the gap for both optimizers. These runs support the existing RMS prenorm and QK norm control.

The [Muon experiments](precision_gap.md) support per-head QKV with five Newton–Schulz iterations. Splitting QKV improved late loss in 12 of 12 comparisons across formats. The [O split](published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/projection_rng/output_heads/README.md) hurt both. Three iterations made training faster and narrowed the precision gap by worsening both models. A smaller gap alone can give the wrong recommendation.

## Frozen models

[Inference snapshots](../inference.md) pack supported weights once, then tune representative shapes before compilation or graph capture. Refresh the snapshot after changing weights. Two trained E128 checkpoints reached [1.021–1.069× at 128–512 tokens](trained_inference/transfer/prefill/e128/short/README.md) and [1.138–1.185× at 4K–8K](trained_inference/transfer/prefill/e128/README.md) against packed MXFP8. MXFP8 scored better. [Final QKV and final experts in MXFP8](trained_inference/transfer/prefill/e128/experts/README.md) recovered 33–46% of the long-prefill loss gap while retaining 1.103–1.143× speed.

These are batched prefill tests. A balanced routing pool can couple tokens across requests. Independent request serving and KV-cache decoding need separate qualification.
