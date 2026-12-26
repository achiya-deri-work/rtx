# Training with a hybrid Muon update on QKV

**Retain five iterations for this model.** Applying 8+2 across Muon made the training step roughly 20% longer. Restricting it to QKV in blocks 2–16 cost under 2% but produced no conclusive late quality gain. Only the restricted variants went through convergence testing.

[Interactive comparison](index.html) · [All seeds](seeds.csv) · [Paired differences](means.csv) · [Update audit](applied.csv) · [Measured costs](timings.csv)

[Training protocol](protocol.md) · [Five-step head-wise controls](../head_muon/README.md) · [NVFP4 results](nv/summary.csv) · [NVFP4 paired effects](nv/means.csv)

We kept five iterations in the first block and changed QKV in blocks 2–16. This isolates the layers where the [prior single-update check](../head_muon/README.md) suggested smaller low-precision update errors under the hybrid polynomial. O, gate, up and down retained the original five-step update. Each block has RMS prenorm and QK norm. RoPE tables and rotation math use FP32. Attention uses BF16 SDPA throughout. The named linear precision covers projection and SiTU forward and backward.

## Cost on both RTX 5090s

[DeepSeek V4 §2.4 and Algorithm 1](https://arxiv.org/pdf/2606.19348#page=14) use the hybrid routine for every independently updated Muon matrix. We timed that scope on our dense model with per-head QKV. The scope of the later-QKV experiment is specific to RTX.

| 8+2 scope | Muon time change | Complete step change | Step time on GPU 0 | Step time on GPU 1 |
|---|---:|---:|---:|---:|
| QKV in blocks 2–16 | +3.8–4.0% | +1.32–1.53% | 26.70 → 27.11 ms | 25.85 → 26.18 ms |
| Same, with RMS matching | +5.1% | +1.81% | 26.69 → 27.18 ms | 25.84 → 26.31 ms |
| All Muon matrices | +55.9–56.6% | +19.76–20.34% | 26.73 → 32.16 ms | 25.84 → 30.95 ms |

The percentages use paired group ratios for full steps and medians from a separate instrumented graph for Muon. Step times are pooled medians. Every candidate took longer in each of the four interleaved groups per board. Each arm has 16 samples of six consecutive updates with a fixed starting state. See [timing percentiles](timings.csv) and the [timing protocol](protocol.md).

For a matrix with smaller dimension m and larger dimension n, one quintic iteration costs approximately 2(2m²n + m³) FLOPs in three products. Per block, the 24 QKV heads are 64 × 512, O is 512 × 512 and the three SiTU matrices have dimensions 512 and 1,280. SiTU accounts for 82.6% of those FLOPs. Adding five steps only to later QKV increases total orthogonalization FLOPs by 3.43%. Applying them everywhere doubles these FLOPs. Wall time also includes memory traffic, normalization and other optimizer operations.

## Convergence at matched precision and optimizer

These are the mean held-out scores across four seeds in the final five observations. The comparison includes 16 new runs and eight archived five-step controls.

| QKV policy | NVFP4 loss | MXFP8 loss | Loss gap | NVFP4 accuracy | MXFP8 accuracy |
|---|---:|---:|---:|---:|---:|
| Five | 0.773651 | 0.766266 | +0.007385 | 76.108% | 76.277% |
| 8+2 raw | 0.773427 | 0.765434 | +0.007993 | 76.128% | 76.375% |
| 8+2 matched | 0.772352 | 0.765837 | +0.006515 | 76.172% | 76.364% |

Matching the update magnitude narrowed the mean NVFP4 gap by 0.000870. The paired 95% interval for the change ran from −0.004013 to +0.002272. The raw variant widened the gap by 0.000608. Its interval ran from −0.000770 to +0.001986. All three policies missed the [frozen endpoint criteria](bounds.csv). The measured cost and small uncertain gains give little reason to extend the schedule to all matrices on this model.

## How much of the change comes from the update scale?

On every step, each affected head starts from its own fifth iterate. The raw recipe continues with three more ordinary iterations and two refinement steps. The matched recipe follows those same extra iterations, then restores the length of that head's fifth iterate. The comparison controls the magnitude at the current state, since different directions lead to different states later.

### NVFP4 trajectories

Four seeds with 12.288M targets apiece. Each row averages five consecutive evaluations on the same 65,536 held-out targets. Negative loss changes favor the candidate. Counts give the number of seeds with lower loss than the five-step reference.

| Window end | Raw loss change | Lower | Matched loss change | Lower |
|---|---:|---:|---:|---:|
| 500 | −0.004329 | 4/4 | +0.003295 | 0/4 |
| 1,000 | −0.002142 | 4/4 | +0.000573 | 1/4 |
| 1,500 | −0.004193 | 4/4 | −0.000028 | 3/4 |
| 2,000 | −0.004320 | 3/4 | −0.001329 | 2/4 |
| 2,500 | −0.002938 | 3/4 | −0.002321 | 4/4 |
| 3,000 | −0.000224 | 3/4 | −0.001299 | 3/4 |

The larger raw steps helped early. At 1,500 updates the matched effect was close to zero. By the final window the two hybrid recipes each won two direct seed comparisons against the other. The raw minus matched mean difference was +0.001075 with a paired 95% Student interval from −0.003230 to +0.005380.

The [NVFP4 update audit](nv/applied.csv) covers 12,000 updates per variant and 360 affected heads per update. Relative to the fifth iterate at each current state, raw updates raised mean RMS from 0.18205 to 0.20006, a 9.89% increase. The average cosine to the fifth iterate was 0.98494. Matched updates kept mean RMS at 0.18203, with 0.00497% mean absolute relative mismatch and 0.196% maximum after the BF16 cast. The average cosine remained 0.98495.

RMS-matched NVFP4 gained 0.0635 percentage points of late accuracy and improved accuracy on all four seeds. Mean late loss fell by 0.001299 with a 95% interval for the change of [−0.003308, +0.000709]. A common BF16 readout showed a similar decrease of 0.001264. Raw NVFP4 gained 0.0191 percentage points of accuracy and its late loss change had a 95% interval of [−0.003131, +0.002682]. Both loss estimates are uncertain. The raw result at the single last evaluation was worse by 0.000728.
