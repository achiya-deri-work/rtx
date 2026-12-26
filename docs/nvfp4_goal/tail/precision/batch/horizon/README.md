# Does the 8K NVFP4 speedup pay for its quality gap?

**The mixed recipe came closest at equal projected training time.** Its five-checkpoint mean loss was lower than MXFP8 on all four seeds. The mean advantage was 0.000618 nats per target, with a paired 95% interval for the difference of [−0.001239, +0.000003]. Mean accuracy was 0.006 percentage points lower. MXFP8 retained its advantage when all recipes saw the same number of tokens.

[Compare budgets interactively](index.html) · [Protocol](protocol.md) · [Means and endpoint checks](summary.csv) · [Paired changes](effects.csv) · [Seeds](seeds.csv) · [Actual update counts](points.csv) · [Data audit](splits.csv)

## Trained checkpoints

Use the 16-block D512 TinyStories decoder, eight 64-channel heads, per-head QKV Muon and AdamW. QKV, O and SiTU are the hidden linears. Every other computation, including BF16 causal attention, stays on the same recipe. Mixed means MXFP8 for V and O forward only. It uses NVFP4 on the other hidden forwards and on **all** hidden linear backward GEMMs. The comparison covers 12 fresh runs on HOME. Every run first reproduced its archived 1,500-step trajectory, final parameters and RNG.

| Budget | Hidden linears | Native loss | Accuracy | BF16 readout loss | BF16 readout accuracy |
|---|---|---:|---:|---:|---:|
| Both | MXFP8 | 0.612091 | 80.550% | 0.611838 | 80.557% |
| Equal data | NVFP4 | 0.618101 | 80.378% | 0.615138 | 80.464% |
| Equal data | Mixed | 0.616990 | 80.408% | 0.614657 | 80.479% |
| Equal projected time | NVFP4 | 0.612613 | 80.489% | 0.609552 | 80.582% |
| Equal projected time | Mixed | 0.611473 | 80.545% | 0.609197 | 80.609% |

Each number averages steps 4,300–4,500 or the corresponding time-matched checkpoints on the same card. The larger held-out split contains 524,288 targets. No 513-byte example appears in more than one split. All seeds share a token order. Seed intervals measure variation from initialization and rounding conditional on that order. They cannot measure ordering effects. The original, smaller split is [reported separately](original.csv).

The projected time comparison uses the earlier [paired full-step rates](../timings.csv), 1.083× and 1.073× over MXFP8. Each card trained the actual extra steps indicated by those rates. The last reference point uses 36.864M targets. Pure NVFP4 saw 4,875 or 4,876 updates and mixed saw 4,829 instead of 4,500. The comparison excludes setup and evaluation. It does not measure elapsed time to a general quality target. Observed training intervals from steps 1,501–4,500 averaged 41.55, 38.36 and 38.72 ms respectively for MXFP8, NVFP4 and mixed. Some untimed inference validation shared a board. Only the original interleaved timings determine the comparison. Peak allocation including resident data and validation was 5,354, 5,176 and 5,175 MiB.

## Why the stopping point matters

| Reference update | Equal data NVFP4 − MX | Equal data mixed − MX | Equal time NVFP4 − MX | Equal time mixed − MX |
|---:|---:|---:|---:|---:|
| 1,500 | +0.00921 | +0.00628 | −0.01500 | −0.01071 |
| 2,250 | +0.00715 | +0.00498 | −0.00005 | +0.00099 |
| 3,000 | +0.00598 | +0.00479 | +0.01236 | +0.00985 |
| 3,750 | +0.00658 | +0.00498 | +0.00567 | +0.00051 |
| 4,500 | +0.00540 | +0.00431 | −0.00568 | +0.00251 |
| Last five | +0.00601 | +0.00490 | +0.00052 | −0.00062 |

On the last equal-time checkpoint alone, full NVFP4 cleared both inherited endpoint limits and mixed cleared only accuracy. Just 50 reference steps earlier full NVFP4 trailed by 0.01090 loss. Neither candidate passed either fixed-data endpoint limit. The earlier margins were calibrated on a different split and training duration. A single crossing provides insufficient evidence to change a default.

In the [secondary analysis](sensitivity.csv), the original smaller readout favored NVFP4 on 103 of 164 overlapping seed windows and mixed on 97. Reducing the assumed speed ratio by 2% brought those counts down to 84 and 87. Increasing it by 2% raised them to 115 and 111. At equal data, MXFP8 won all 164 comparisons against both alternatives. These windows share checkpoints and are not independent samples.

**Readout precision matters.** At equal time, both low-precision recipes gave better BF16 readout loss on all four seeds. The mixed advantage was 0.00264 versus 0.00062 in native arithmetic. This suggests testing a higher-precision deployment readout on the same trained weights. An MXFP8 deployment improvement has yet to be established. Keep full MXFP8 for fixed-token quality and take the mixed recipe forward as a time-budget candidate on other models and independent data orders.
