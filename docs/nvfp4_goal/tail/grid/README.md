# Which late projections benefit from extra precision?

[Interactive dashboard](index.html) · [Design and reproduction](protocol.md) · [All paired scores](paired.csv) · [Scale interactions](interaction.csv) · [Longer schedule](long-six/interaction.csv) · [Expert variance](experts/README.md)

## Does 4/6 help the last-four policy?

The answer depended on depth, batch and the point in training. Below, the intervention is MXFP8 forward for V, O and SiTU down in the last four blocks. Negative numbers mean lower loss. The interaction is the change caused by the tail with 4/6 minus the change caused by the tail with /6. The first column of loss changes instead isolates the effect of 4/6 with no protected projections.

| Blocks | Targets per step | 4/6 alone vs /6 | Tail with /6 | Tail with 4/6 | Interaction | Interaction by seed |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 4,096 | −0.00656 | −0.00474 | +0.00205 | +0.00679 | +0.00827, +0.00532 |
| 8 | 8,192 | −0.00171 | +0.00048 | −0.00169 | −0.00218 | +0.00055, −0.00490 |
| 16 | 4,096 | +0.00042 | +0.00113 | −0.00203 | −0.00316 | −0.00206, −0.00427 |
| 16 | 8,192 | −0.00198 | +0.00057 | −0.00024 | −0.00081 | −0.00044, −0.00118 |

Each value averages two seeds over the last three evaluations of 4.096M training targets. At 16 blocks both seeds favor the interaction at both batch sizes. At the larger batch the tail itself wins only one seed. At eight blocks and the smaller batch the two changes overlap, and adding the tail to 4/6 makes the result worse on both seeds. The eight-block, large-batch benefit also disappears on the common BF16 readout (+0.00033).

Batch 16 has 500 Muon updates at the same LR versus 1,000 at batch 8. Doubling the batch increased the all-NVFP4 4/6 late loss from 0.90696 to 0.96356 at eight blocks and 0.88801 to 0.93236 at 16. The impact of fewer updates under this schedule is much larger than the precision effects. At the halfway point of the 16-block, 4,096-target run, the interaction was +0.00036. Its direction changed over the next 2.048M targets.

## Does the interaction persist?

The independent 16-block schedule at 4,096 targets per step gave a different answer. The table shows five-evaluation mean losses within the two longer runs, seeds 713 and 714. Both trained with a 300-update warmup. Columns headed “tail” upgrade V, O and down to MXFP8.

| End update | /6 | 4/6 | /6 + tail | 4/6 + tail | Interaction |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 0.94324 | 0.94266 | 0.94123 | 0.94119 | +0.00055 |
| 2,000 | 0.83963 | 0.83454 | 0.83545 | 0.83645 | +0.00608 |
| 3,000 | 0.78197 | 0.77860 | 0.77902 | 0.77956 | +0.00390 |

By 12.288M targets, either change alone recovered roughly 0.003 loss versus /6. Stacking them gave no additional mean gain. The interaction was positive for both seeds (+0.00420 and +0.00361). With all trained models evaluated under a common BF16 readout the interaction was also positive (+0.00477). At this duration, the tail and 4/6 appear to address overlapping problems. These two runs per policy cannot establish the cause or a general relationship with depth.

The [paired timings](../long/README.md) measured 2.2% more step time for the MXFP8 tail and 2.6% for BF16 versus 4/6 alone. The /6 probe was designed for numerical control, so its timings should not be used to estimate a production speed advantage.

## Which two projections?

These loss changes compare each final-four policy with unprotected 4/6 at 4,096 targets per step, after 4.096M targets. D denotes SiTU down. All other blocks, Q/K and gate/up remain in NVFP4.

| Blocks | Precision | V + O | V + D | O + D | V + O + D |
|---:|---|---:|---:|---:|---:|
| 16 | MXFP8 | −0.00046 | −0.00119 | −0.00071 | −0.00203 |
| 16 | BF16 | −0.00117 | −0.00115 | +0.00066 | −0.00113 |
| 8 | MXFP8 | 0.00000 | +0.00210 | +0.00188 | +0.00205 |
| 8 | BF16 | −0.00095 | +0.00143 | +0.00229 | −0.00040 |

- **16 blocks, BF16.** V + O and V + down each recovered essentially the full mean gain and helped both seeds. O + down split the seeds and lost on average. V is the common member. This does not establish that V alone explains the gain.
- **16 blocks, MXFP8.** V + down helped both seeds, retaining 59% of the mean loss reduction. Its advantage over the control was 0.00201 and 0.00038. The full trio improved by 0.00051 and 0.00355, respectively. The marginal value of O switches sign across seeds. The ratio is descriptive and too unstable to use as a general rule.
- **Eight blocks.** There is no mean MXFP8 gain to retain. V + O is the strongest BF16 pair by mean. No single pair won across both depths and formats.

These pair tests cover the short schedule only. They do not establish which two projections to protect at 12.288M targets. With little evidence for protecting the trio over that duration, I would retain ordinary 4/6. If targeting a short 16-block run specifically, V + down is the MXFP8 candidate to test against the full trio.

## Routed experts

The [fixed-route study](experts/README.md) isolates NVFP4 error in six trained MoE checkpoints. The weighted four-expert combination reduced local error variance by 67% for Muon and 64% for AdamW versus retaining only the largest router weight. This study did not vary precision by MoE layer or retrain with fewer routes.
