# Can MXFP8 warmup recover the early learning gap?

[Protocol](../protocol.md) · [Aggregate results](summary.csv) · [By seed](seeds.csv) · [Paired differences](differences.csv) · [Confidence limits](limits.csv) · [Transition checks](switch.csv) · [Five-evaluation curves](curves.csv) · [Equal-time estimates](equal_time.csv)

**Keep a single precision schedule for this decoder.** Switching from full MXFP8 to full NVFP4 after the 300 learning-rate warmup updates substantially reduced the early gap. The benefit disappeared by update 2,000. Across four seeds the hybrid finished with late loss 0.00063 higher than pure NVFP4 and 0.00769 higher than pure MXFP8.

All three recipes use the same 16 blocks, BF16 attention, RMS prenorm, QK norm, FP32 RoPE, grouped Muon and AdamW. Each sees the same ordered 12.288M training targets per seed. Only the precision of QKV, O and SiTU changes across schedules, in both passes.

## Held-out loss

| Window ending at update | MXFP8 | MXFP8 through 300 | NVFP4 |
|---:|---:|---:|---:|
| 500 | 1.55572 | 1.55978 | 1.60497 |
| 800 | 1.02369 | 1.03426 | 1.04686 |
| 1,000 | 0.92419 | 0.93461 | 0.94125 |
| 1,500 | 0.87889 | 0.88940 | 0.89192 |
| 2,000 | 0.82657 | 0.83673 | 0.83403 |
| 2,500 | 0.78077 | 0.78829 | 0.78682 |
| 3,000 | 0.77120 | 0.77889 | 0.77825 |

Each window averages five held-out evaluations 100 updates apart. Three of the first five hybrid evaluations still used MXFP8. The 800 window includes only evaluations after the precision change. Immediately after changing precision on identical weights, mean loss increased by 0.01369 and accuracy fell by 0.359 percentage points. The common BF16 evaluation was identical across the switch, as were the parameter objects, training state and CUDA RNG. The first three training intervals and the evaluations through update 300 exactly matched pure MXFP8.

Late loss relative to pure NVFP4 changed by +0.00084, −0.00182, −0.00193 and +0.00545 for seeds 713–716. The sample standard deviation of 0.00346 exceeds the mean change. On a common BF16 readout, late loss increased by 0.00122 on average. All four seeds lost to pure MXFP8 on late native loss and accuracy. Neither frozen endpoint bound passed.

## Resource and time cost

| Measure | MXFP8 | MXFP8 through 300 | NVFP4 |
|---|---:|---:|---:|
| Late accuracy | 76.146% | 75.956% | 75.982% |
| Common BF16 late loss | 0.77092 | 0.77603 | 0.77482 |
| Final loss | 0.80576 | 0.81468 | 0.81122 |
| Final accuracy | 75.203% | 75.048% | 75.143% |
| Peak allocated MiB | 2,906 | 3,291 | 2,773 |
| Observed targets/s, steps 401–3,000 | 146,765 | 153,988 | 153,951 |
| Estimated update-only seconds | 83.56 | 79.95 | 79.54 |
| Mean measured worker seconds | 93.66 | 95.26 | 91.66 |

The model combines each board's paired steady rates for 300 MXFP8 and 2,700 NVFP4 updates. It excludes graph setup, checks, evaluation and extra warmup work. With those included, the observed hybrid took longer on average than either control. On the first seed on each board, the 100 updates containing the transition took 12.7–12.8 seconds including checks and compilation. On the second seed in each process that fell to 3.6 seconds. The observed whole runs were separate, so these times describe the experiment and cannot establish a paired speedup.

For each of 11 stopping points from 2,000 through 3,000, both curves are interpolated at the projected time the faster schedule reaches that point. The hybrid achieved lower loss than pure NVFP4 in 13 of 44 overlapping seed and time comparisons, and lower loss than pure MXFP8 in 16. The comparisons use different numbers of training targets and are correlated. The hybrid does not establish a time-to-quality advantage.
