# Full NVFP4 versus MXFP8 on the 16-block Muon decoder

[Head-wise Muon follow-up](head_muon/README.md) splits QKV into 24 matrices per block. The measurements on this page use the original whole-matrix optimizer.

[Separating projection forward and backward](directions/README.md) controls stochastic rounding across the four NVFP4 SiTU schedules. It also measures attention readout precision and local gradient error on trained models.

[Interactive curves and profile](index.html) · [Protocol and reproduction](protocol.md) · [Seed scores](seeds.csv) · [Paired differences](pairs.csv) · [Summary and limits](summary.csv) · [Margins](margins.json)

**At fixed tokens, MXFP8 retained a quality advantage.** All four paired seeds favored MXFP8 in the five-evaluation late window. The mean gap narrowed from 0.00706 to 0.00390 on a common BF16 readout. Roughly 55% persisted after changing evaluation precision.

The [four-way comparison](cross/README.md) separates attention projections from the SiTU MLP. Changing SiTU alone saved more time and cost less mean validation loss than changing QKV and O alone. Three of four seeds agreed on the loss ordering. Neither mixed recipe cleared both endpoint criteria.

[Separating QKV and O](split/README.md) while keeping NVFP4 SiTU gave about 4.1% higher update rates for either mixed recipe. The difference in late loss between the two was concentrated in one seed. [Compare any two schedules](split/index.html).

[MXFP8 during warmup](warmup/README.md) helped early learning. After switching both paths to NVFP4 at update 300, the advantage over pure NVFP4 disappeared by update 2,000. The switch raised peak allocation by 518 MiB versus using NVFP4 throughout.

This is a fresh comparison under the revised initialization and residual policy. Both attention projections and both SiTU projections use the stated precision for forward and backward. Attention itself stays BF16, including the input to the FP32 RoPE rotation. The tied embedding and vocabulary head stay BF16. Both branches retain RMS prenorm, and attention uses QK norm. All runs use the same five-iteration grouped Muon with AdamW on the remaining parameters. Each run sees 12.288M training targets. Each evaluation uses the same disjoint 65,536 targets. Seeds 713 and 714 reproduced the original NVFP4 trajectories exactly after the decoder RoPE cast fix, including every reported statistic, final parameter digest and random state.

| Mean across four seeds | MXFP8 | NVFP4 | NVFP4 change |
|---|---:|---:|---:|
| Loss at step 3,000 | 0.80576 | 0.81122 | +0.00546 |
| Accuracy at step 3,000 | 75.203% | 75.143% | −0.060 pp |
| Loss over steps 2,600–3,000 | 0.77120 | 0.77825 | +0.00706 |
| Accuracy over steps 2,600–3,000 | 76.146% | 75.982% | −0.164 pp |
| Common BF16 late loss | 0.77092 | 0.77482 | +0.00390 |
| Common BF16 late accuracy | 76.161% | 76.116% | −0.046 pp |
| Peak allocated MiB | 2,906.4 | 2,772.6 | −133.8 |
| Updates clipped at norm 1 | 58.9% | 59.7% | +0.9 pp |

The paired upper endpoint loss limit was +0.01112 against a +0.00079 margin. The lower accuracy limit was −0.241 percentage points against −0.109. Neither cleared the frozen criterion. This four-seed comparison is exploratory. In particular the endpoint alone is sensitive to the data order and had higher losses for both precisions than the preceding evaluations. Both sets of weights trained with finite metrics through all 3,000 steps.

## When the loss gap appears

Each entry is the NVFP4 change against MXFP8 in the five-evaluation window ending at that update. Each evaluation uses the same ordered held-out samples. Early training is substantially slower to learn with NVFP4 in this model. By step 2,000 the gap becomes smaller, then moves within a narrow range for the remaining steps.

| Update | Native loss change | Common BF16 loss change | Accuracy change, pp |
|---:|---:|---:|---:|
| 500 | +0.04925 | +0.04684 | −1.433 |
| 1,000 | +0.01706 | +0.01365 | −0.489 |
| 1,500 | +0.01303 | +0.00966 | −0.405 |
| 2,000 | +0.00746 | +0.00467 | −0.210 |
| 2,500 | +0.00605 | +0.00357 | −0.160 |
| 3,000 | +0.00706 | +0.00390 | −0.164 |

## Complete update speed

[Paired timings](timings.csv) · [Phase measurements](phases.csv) · [GPU 0 raw samples](paired-pre-713.json) · [GPU 1 raw samples](paired-pre-714.json)

| HOME | MXFP8 p50 / p95 / p99, ms | NVFP4 p50 / p95 / p99, ms | Paired throughput gain |
|---|---|---|---:|
| GPU 0 | 28.32 / 28.38 / 28.39 | 26.99 / 27.05 / 27.06 | 4.97% |
| GPU 1 | 27.39 / 27.40 / 27.41 | 26.05 / 26.07 / 26.08 | 5.13% |

Each board ran four interleaved groups. All eight favored NVFP4. Each percentile summarizes 16 observations of six consecutive CUDA Graph updates, including optimization, with GPU-resident inputs. The separate phase capture matched uninstrumented replay at every one of 18 steps per arm per device and reproduced the optimizer state, weights and RNG at step 518. These measurements do not establish an ordinary Inductor speedup.

| GPU and precision | Forward ms | Backward ms | Muon ms | Other update work ms |
|---|---:|---:|---:|---:|
| 0 MXFP8 | 5.286 | 12.322 | 9.835 | 0.829 |
| 0 NVFP4 | 4.685 | 11.565 | 9.813 | 0.825 |
| 1 MXFP8 | 5.103 | 11.948 | 9.453 | 0.827 |
| 1 NVFP4 | 4.520 | 11.232 | 9.360 | 0.821 |

Both boards saved about 0.6 ms in model forward and 0.7–0.8 ms in backward. Muon alone consumes about 36% of NVFP4 update time. The other work includes FP32 master gradients, clipping, AdamW and the BF16 weight refresh. Phase medians exclude the batch copy and output clones and need not add up to the paired median. Across complete training workers including validation and in-process setup, the observed mean duration was 93.66 s for MXFP8 and 91.66 s for NVFP4. Those worker durations were measured sequentially and are descriptive.

## Can the extra updates compensate?

[First threshold crossings](thresholds.csv) · [Equal-time estimates](equal_time.csv) · [Moving averages](windows.csv)

| Target loss | Estimated MXFP8 seconds | Estimated NVFP4 seconds |
|---:|---:|---:|
| 0.86 | 52.92 | 50.38 |
| 0.84 | 53.61 | 53.03 |
| 0.82 | 61.28 | 58.33 |
| 0.80 | 65.44 | 66.29 |
| 0.78 | 72.42 | 68.94 |

Both first reached a five-point mean of 0.78 or lower at step 2,600 for every seed. The measured throughput advantage therefore translates into an estimated 3.48 s earlier crossing. The cadence is 100 steps. A crossing does not imply sustained lower loss.

At the projected time NVFP4 finishes 3,000 steps, MXFP8 has finished about 2,854–2,858. The interpolated five-point loss favors MXFP8 by 0.01793. But moving the stopping time in 100-step increments through the last 1,000 steps flips the result repeatedly. NVFP4 wins 22 of 44 overlapping comparisons with a mean change of −0.00078. Different update counts expose different portions of the same ordered data and the validation curves fluctuate together. There is no dependable equal-time quality winner here. For a fixed number of tokens, retain MXFP8 as the safer quality reference.
