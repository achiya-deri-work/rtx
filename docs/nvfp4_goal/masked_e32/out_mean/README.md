# Does correcting the sequence mean help E32?

[Interactive results](index.html) · [Protocol and reproduction](protocol.md) · [Training summary](summary.csv) · [Paired changes](pairs.csv) · [Individual seeds](seeds.csv) · [Validation checkpoints](checks.csv) · [Timings](groups.csv)

**Keep the two-choice QK and O input-gradient packer as the candidate. Leave sequence correction off.** On this bidirectional MoE the extra correction increased mean loss under both optimizers relative to two-choice packing alone. All six paired runs lost throughput. The [dense D512 result](../../masked_dense/directions/gradients/output/README.md) did not transfer reliably.

For the attention output projection Y = A Wᵀ, we want dA = dY W. We measure the difference between the sequence mean of the NVFP4 result and the product of mean dY with W in FP32. Subtract this error from every token of dA in the sequence, then round to BF16. This requires one extra 16 × 512 by 512 × 512 product per layer and two reductions. The standard NVFP4 forward, local dW calculation and optimizer recipes stay fixed.

## Learning at equal data

Each row averages three runs of 1,500 updates for each optimizer. Loss is in nats per masked byte on 157,696 held-out targets. The common column evaluates those same weights using MXFP8 for the hidden projections and SiTU layers. Speeds compare complete updates with the corresponding MXFP8 control. All arms use the same BF16 attention core, RMS prenorm and QK RMSNorm.

| Optimizer | Policy | Native loss | Accuracy | Common loss | Update ms | Speed |
|---|---|---:|---:|---:|---:|---:|
| AdamW | MXFP8 | 0.46687 | 85.85% | 0.46687 | 10.067 | 1.000× |
| AdamW | Standard NVFP4 | 0.47795 | 85.55% | 0.47595 | 8.732 | 1.154× |
| AdamW | Two-choice | **0.47302** | 85.75% | **0.47081** | 8.702 | **1.157×** |
| AdamW | Sequence mean | 0.47386 | 85.70% | 0.47173 | 8.847 | 1.139× |
| AdamW | Both | 0.47419 | 85.68% | 0.47184 | 8.845 | 1.138× |
| Muon + AdamW | MXFP8 | 0.43158 | 86.90% | 0.43158 | 11.758 | 1.000× |
| Muon + AdamW | Standard NVFP4 | 0.44403 | 86.48% | 0.43947 | 10.439 | 1.127× |
| Muon + AdamW | Two-choice | **0.44115** | 86.58% | **0.43709** | 10.413 | **1.129×** |
| Muon + AdamW | Sequence mean | 0.44914 | 86.37% | 0.44506 | 10.563 | 1.112× |
| Muon + AdamW | Both | 0.44558 | 86.44% | 0.44114 | 10.540 | 1.115× |

### Effect of adding the correction

Negative changes in native loss favor adding the correction. The last column counts faster groups over three seeds and four interleaved groups per seed.

| Optimizer | Starting point | Seed 741 | Seed 742 | Seed 743 | Mean ± paired SD | Faster |
|---|---|---:|---:|---:|---:|---:|
| AdamW | Standard | −0.01486 | −0.00067 | +0.00325 | −0.00409 ± 0.00953 | 0/12 |
| AdamW | Two-choice | −0.00665 | +0.00625 | +0.00392 | +0.00117 ± 0.00688 | 0/12 |
| Muon + AdamW | Standard | +0.00738 | +0.00517 | +0.00281 | +0.00512 ± 0.00229 | 0/12 |
| Muon + AdamW | Two-choice | +0.00672 | +0.00308 | +0.00348 | +0.00443 ± 0.00200 | 0/12 |

AdamW's apparent benefit over standard NVFP4 depends on seed 741. The other two average a 0.00129 regression. Against two-choice alone the smaller validation window averaged over the last two checkpoints favors combining the changes for AdamW, while the larger final window favors two-choice alone. With Muon, adding the correction worsened every seed on the larger window, including with the common evaluator.

All 30 trajectories finished with finite state. The 18 repeated controls matched 27,000 archived training readings, 90 checkpoint evaluations and the final native and common scores exactly. They reuse the original seeds. The new evidence concerns adding the correction. The unchanged two-choice controls are repeat measurements of throughput and reproducibility.

## Where the numerical improvement disappears

[Per-step V spikes](spikes.csv) · [Optimizer stages and paired changes](stages.csv) · [Previous gradient diagnosis](../../gradient_diagnosis.md)

The probe replays 150 identical starting states. The reference uses the same NVFP4 forward with MXFP8 backward. V spikes count 1,440 early head observations per optimizer above 1.10× the reference gradient norm. The other columns are median relative L2 differences across 33 later states from updates 384–1,500. Each optimizer has its own trajectory.

| Optimizer | Policy | V spikes | Raw V | Nesterov V | V update | O update | All hidden updates |
|---|---|---:|---:|---:|---:|---:|---:|
| AdamW | Standard | 237 | 12.32% | | 6.47% | 6.73% | 11.48% |
| AdamW | Two-choice | 196 | 12.32% | | 6.39% | 6.72% | 11.46% |
| AdamW | Sequence mean | 4 | 11.56% | | 6.15% | 6.71% | 11.47% |
| AdamW | Both | 3 | 11.59% | | 6.11% | 6.70% | 11.45% |
| Muon | Standard | 273 | 17.25% | 12.48% | 34.05% | 32.84% | 36.71% |
| Muon | Two-choice | 163 | 17.31% | 12.31% | 33.87% | 32.83% | 36.85% |
| Muon | Sequence mean | 1 | 15.23% | 10.83% | 33.97% | 32.88% | 36.81% |
| Muon | Both | 0 | 15.09% | 10.81% | 33.88% | 32.88% | 36.78% |

**The change survives momentum and disappears during Muon's orthogonalization and update.** Adding mean correction to the two-choice path moved V closer to the reference in 33 of 33 raw gradients and 33 of 33 Nesterov inputs. It improved only 9 of 33 actual V updates. The median within-state change in relative error was −2.09 percentage points before clipping, −1.44 after Nesterov and +0.11 at the FP32 master update. With AdamW, all 33 V updates improved by a median of 0.33 percentage points. These are repeated observations from three seeds. A median of paired differences can differ from subtracting two column medians.

For Muon the combination erased every early V crossing and still increased validation loss relative to two-choice alone on three of three seeds. The experiment shows why the spike count alone is a poor criterion for choosing a precision policy. The correction runs throughout training, so this comparison cannot isolate the loss effect of the early spikes alone.

## Learning at matched training time

The [time budget replay](clock.csv) uses each measured speed ratio to find the corresponding whole MXFP8 step for each NVFP4 run at step 1,500. We reran the original MXFP8 schedule to those steps and evaluated the actual weights. Timing is estimated. Loss is measured on the same 157,696 targets. Negative changes favor NVFP4.

| Optimizer | NVFP4 policy | MXFP8 steps | Loss Δ | Accuracy Δ, pp | Loss wins |
|---|---|---:|---:|---:|---:|
| AdamW | Standard | 1,299–1,305 | −0.02628 | +0.753 | 3/3 |
| AdamW | Two-choice | 1,298–1,300 | −0.03476 | +1.105 | 3/3 |
| AdamW | Sequence mean | 1,316–1,321 | −0.03504 | +1.088 | 3/3 |
| AdamW | Both | 1,318–1,321 | −0.03590 | +1.131 | 3/3 |
| Muon + AdamW | Standard | 1,331–1,338 | −0.01357 | +0.411 | 3/3 |
| Muon + AdamW | Two-choice | 1,329–1,333 | −0.01493 | +0.434 | 3/3 |
| Muon + AdamW | Sequence mean | 1,345–1,353 | −0.00415 | +0.163 | 2/3 |
| Muon + AdamW | Both | 1,344–1,353 | −0.00984 | +0.295 | 3/3 |

MXFP8 uses a different checkpoint for each comparison. Small differences between these deltas can reflect validation fluctuations between nearby MXFP8 steps. The direct comparison between NVFP4 arms at 1,500 updates favors two-choice alone for both mean loss and throughput. It still trails MXFP8 at equal tokens by 0.00616 nats with AdamW and 0.00957 with Muon. Neither optimizer reaches the 1.30× full-update throughput goal on E32.
