# Dense NVFP4 encoder training at 8K tokens

**Integration follow-up** · [D512](stack/README.md) and [D1024](stack1024/README.md) cover the tunable projection and SiTU layers, full updates, checkpoint continuation and frozen replay. [Muon inference](muon_prefill/README.md) adds both widths and links the corresponding [AdamW results](inference.csv) by checkpoint hash.

[D512 AdamW with joint SiTU packing](refresh/pack_grid/README.md) reached 1.30322× MXFP8, passing all 12 groups at 1,500 updates across three seeds. Both dense widths now meet the AdamW target. Muon remains below target at both widths. The earlier tables below describe the original schedules.

[Projection gradient packing](../projection_dy/README.md) compares QKV and O backward changes at both widths against two MoE encoders. D512 results depended strongly on the seed.

[Interactive gradient diagnosis and SiTU training study](joint_rotation/index.html) compares both widths block by block, from the raw gradients to the FP32 updates. [Results and limitations](joint_rotation/README.md) cover combining short rotations and nearest rounding on three seeds.

[SiTU gradient rounding at D1024](rounding_width/README.md) repeats the D512 nearest-scale study on three seeds with each optimizer. It includes MXFP8 and standard NVFP4 controls, complete update timings and a second validation window.

[Forward and backward precision](directions/README.md) compares the two native recipes with the two crossed paths. [Interactive loss and accuracy](directions/index.html) shows how each effect changes with training.

[D512 precision switches](precision_tail/README.md) compare equal numbers of MXFP8 updates at the start and end of training. [Explore the two validation windows](precision_tail/index.html) by optimizer, seed and evaluation precision.

[Dense update comparison](refresh/README.md) measured 18.8% faster NVFP4 steps at D512 and 4.4% at D1024 from batching Muon. Both precisions matched their original histories for 524 updates. With the same optimizer improvement, NVFP4 reached 1.193× MXFP8 at D512 and 1.239× at D1024. Retuning raised D1024 to 1.244×.

[18.2M dashboard](d512/index.html) · [96.8M dashboard](d1024/index.html) · [Model summary](models.csv) · [Protocol](protocol.md)

**D1024 AdamW sustained 1.397× MXFP8 across three seeds.** All 12 timing groups exceeded 1.395×. The other three configurations fell short of the 1.30× complete-update target. All 24 runs finished 1,500 updates with finite metrics and final state.

Both dense models use RMSNorm before each branch, QK RMSNorm, FP32 rotary tables and BF16 bidirectional attention. QKV, O and both SiTU projections switch between MXFP8 and NVFP4 in forward and backward. The training comparison includes fresh weight preparation, global clipping and optimizer updates. It excludes validation, tuning, graph setup and scheduled pauses. The 18.2M encoder uses six D512 H1280 blocks. The 96.8M encoder uses eight D1024 H2560 blocks.

## What the loss difference means

Each entry is a three-seed mean after 12,288,000 input bytes, including 1,848,000 masked training targets. Loss is mean cross-entropy in nats per hidden validation byte. The two models in a pair start identically and see identical masks. Each validation uses the same 19,712 targets. Deltas are NVFP4 minus MXFP8. The final column reports the loss difference when both trained weight sets are evaluated in the same MXFP8 graph.

| Width | Optimizer | MX loss | NV loss | Δ loss | MX accuracy | NV accuracy | Δ accuracy, pp | Δ loss with MX readout |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 512 | AdamW | 0.55204 | 0.55876 | +0.00672 | 83.51% | 83.35% | −0.157 | +0.00349 |
| 512 | Muon + AdamW | 0.50773 | 0.52077 | +0.01303 | 84.87% | 84.30% | −0.561 | +0.00944 |
| 1024 | AdamW | 0.50959 | 0.51732 | +0.00773 | 84.64% | 84.61% | −0.032 | +0.00664 |
| 1024 | Muon + AdamW | 0.44560 | 0.45983 | +0.01423 | 86.72% | 86.36% | −0.362 | +0.01153 |

- **AdamW** had a small mean gap with substantial seed variation. NVFP4 achieved lower loss on seed 742 at both widths. The sample standard deviation of paired loss differences was 0.02385 at D512 and 0.01368 at D1024. Three seeds do not establish equivalence.
- **Muon plus AdamW** favored MXFP8 at equal updates on all six native comparisons. The common MXFP8 readout narrowed the average gap at both widths. Most of the mean gap remained in the learned weights. These runs cannot identify which projection or training direction caused it.
- Each optimizer stayed fixed. In particular, Muon treated each QKV head and the two halves of gate/up independently. The tied embedding and norms used AdamW.

[Individual D512 pairs](d512/seeds.csv) · [D1024 pairs](d1024/seeds.csv)

## Training time and checkpoint sensitivity

For each NVFP4 checkpoint, the time comparison takes the first MXFP8 checkpoint at or beyond that elapsed training time. The interval is 93 updates. The last-four columns average updates 1,221, 1,314, 1,407 and 1,500 of NVFP4. They show how sensitive the result is to the choice of endpoint.

| Width | Optimizer | MX updates vs NV 1,500 | Δ loss at time | Δ accuracy at time, pp | Last four Δ loss at time | Last four Δ loss at equal updates |
|---|---|---:|---:|---:|---:|---:|
| 512 | AdamW | 1,221 | −0.03500 | +1.119 | −0.01039 | +0.01028 |
| 512 | Muon + AdamW | 1,314 | +0.03118 | −1.028 | +0.00424 | +0.01727 |
| 1024 | AdamW | 1,128 | +0.01318 | −0.265 | −0.03154 | +0.00178 |
| 1024 | Muon + AdamW | 1,314 | +0.03481 | −0.785 | +0.00672 | +0.01451 |

At D1024 AdamW the time comparison changes sign between the endpoint and the late mean. Both formats' losses fluctuate across successive data windows. At D1024 Muon the rounded-up reference gets about three additional seconds. Interpret these results as comparisons against discrete, conservative MXFP8 checkpoints. The data do not support a general quality win at equal time.

[D512 curves](d512/curves.csv) · [D1024 curves](d1024/curves.csv)

## Complete update performance

Each time cell gives MXFP8 → NVFP4 in milliseconds. The ratios use paired group medians. Each phase samples the final update of each timed window. Incremental resident memory includes allocator and graph effects in paired processes.

| Width | Optimizer | Full update | Speed | Forward | Backward | Optimizer | Resident MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 512 | AdamW | 6.46 → 5.09 | 1.269× | 1.68 → 1.18 | 4.16 → 3.29 | 0.62 → 0.62 | 456 → 363 |
| 512 | Muon + AdamW | 9.48 → 8.13 | 1.166× | 1.59 → 1.13 | 4.05 → 3.18 | 3.82 → 3.82 | 312 → 217 |
| 1024 | AdamW | 22.92 → 16.40 | 1.397× | 6.08 → 3.76 | 13.94 → 9.72 | 2.89 → 2.89 | 2,114 → 1,858 |
| 1024 | Muon + AdamW | 33.25 → 27.09 | 1.227× | 5.54 → 3.39 | 13.17 → 9.19 | 14.46 → 14.48 | 1,377 → 1,121 |

**The two widths need different work.** At D512, forward plus backward reached only 1.303–1.311×. Even if a shared optimizer cost just 0.16 ms, the complete updates would be at or below the target within measurement precision. Prioritize the model's backward path. At D1024, the phase sums reached 1.48–1.49×. The ungrouped dense Muon reference takes about 53% of the NVFP4 step. Given unchanged model timings, a common optimizer time of about 7.9 ms would meet the 1.30× goal. This estimate assumes the optimizer is equally fast for both precisions.

[D512 phase distributions](d512/updates.csv) · [D1024 phase distributions](d1024/updates.csv)

## Inference with identical learned weights

Both formats use the NVFP4-trained AdamW checkpoint from seed 741 for each width. Only the inference policy changes. The original training-mode loss and accuracy reproduced exactly before conversion. Each low-precision arm prequantizes all hidden projections including SiTU, with a shared BF16 attention core. The BF16 comparison also uses BF16 for all hidden projections. The timing covers a new input copy through complete logits, with 16 rotating inputs and 16 timed samples per arm. Targets at 128 bytes come from the first 128 positions of the masked 512-byte sequences.

| Width | Batch × length | NVFP4 µs | MXFP8 µs | Speed vs MX | Speed vs BF16 | Δ loss vs MX | Δ accuracy vs MX, pp |
|---|---|---:|---:|---:|---:|---:|---:|
| 512 | 1 × 128 | 170 | 247 | 1.448× | 1.063× | +0.00347 | +0.082 |
| 512 | 1 × 512 | 207 | 281 | 1.360× | 1.339× | +0.00369 | −0.056 |
| 512 | 8 × 512 | 568 | 771 | 1.355× | 1.931× | +0.00296 | −0.051 |
| 512 | 16 × 512 | 1,020 | 1,436 | 1.405× | 2.185× | +0.00293 | −0.061 |
| 1024 | 1 × 128 | 277 | 479 | 1.725× | 1.346× | +0.00014 | +0.020 |
| 1024 | 1 × 512 | 412 | 752 | 1.825× | 2.002× | +0.00187 | −0.020 |
| 1024 | 8 × 512 | 1,802 | 2,971 | 1.645× | 2.835× | +0.00177 | 0.000 |
| 1024 | 16 × 512 | 3,354 | 5,646 | 1.681× | 2.843× | +0.00186 | 0.000 |

Packed NVFP4 used 10.72 and 53.29 MiB of model tensors, compared with 18.81 and 96.42 MiB for packed MXFP8. The four first calls together cost 37.9 and 41.3 seconds for NVFP4, falling to 6.5 and 8.1 seconds after process restart. MXFP8 took 185.2 and 184.6 seconds cold and 4.7 and 5.0 seconds on restart. These sums include kernel compilation. Snapshot preparation and graph compilation are separate. The two formats have different candidate spaces. All eager hashes, selected plans, winner records and tuning journals matched after restart. Graph outputs matched compiled outputs across all 16 inputs before and after timing.

[Paired measurements and tails](inference.csv) · [D512 cold](d512/inference.cold.json) · [D512 replay](d512/inference.timed.json) · [D1024 cold](d1024/inference.cold.json) · [D1024 replay](d1024/inference.timed.json)
