# SiTU weight gradients by depth on the D512 encoder

[Interactive comparison](index.html) · [Protocol](protocol.md) · [Scores by seed](seeds.csv) · [Timing groups](groups.csv) · [Observed updates](replay.csv) · [Full summary](summary.csv)

## Where higher precision helps learning

The first two SiTU blocks accounted for [42.7% of the late squared Muon update discrepancy](../../../joint_rotation/README.md). Switching their weight gradients to MXFP8 recovered just 4% of the mean final loss gap. The middle and last pairs recovered 27% and 23% respectively. With AdamW the first two blocks showed the largest mean gain.

Each row averages three 1,500-update runs on the same 157,696 separate masked targets. Loss is in nats per masked byte. The common evaluator scores the same weights using MXFP8 linears throughout. Each change keeps the original NVFP4 forward, the input gradients and both attention projection rules fixed.

| SiTU dW switched | Muon loss | Muon Δ, common | AdamW loss | AdamW Δ, common |
|---|---:|---:|---:|---:|
| None | 0.45065 | 0 | 0.48820 | 0 |
| Blocks 1–2 | 0.45012 | +0.00006 | 0.48537 | −0.00330 |
| Blocks 3–4 | 0.44695 | −0.00346 | 0.48828 | +0.00038 |
| Blocks 5–6 | 0.44745 | −0.00400 | 0.48655 | −0.00151 |
| Blocks 1–6 | 0.44638 | −0.00403 | 0.48596 | −0.00152 |

All-MXFP8 training reached 0.43686 with Muon and 0.48164 with AdamW. The Muon interventions each improved native loss on seeds 741 and 742 and regressed on 743. The largest loss reductions from blocks 3–4 and 5–6 both came from seed 741. Their mean ranking reversed on the common evaluator. Even changing all six blocks left 69% of the Muon gap at equal tokens.

The diagnostic computes the MXFP8 sublayer at the same input to obtain both weight gradients. This extra work cost 13–14% of full training throughput with Muon and 18% with AdamW for two blocks. Switching all six cost 31% and 39% respectively. It cannot justify a production change. The all-six Muon histories reproduced the [original intervention](../roles/README.md) exactly.

## Can the existing NVFP4 packer help?

The second study uses one forward and one backward throughout. The change sets a threshold of 0.5 when the fused SiTU packer rounds MS-EDEN gradient scales to E4M3 on selected sides. The other sides retain stochastic rounding. Every gradient GEMM remains NVFP4 in these variants. The [protocol](protocol.md) describes how the hidden derivative also enters gate/up weight gradients.

| Where scales round to nearest | AdamW loss | Wins | Update speed vs MX | Muon loss | Wins | Update speed vs MX |
|---|---:|---:|---:|---:|---:|---:|
| Neither | 0.48820 | — | 1.2982× | 0.45065 | — | 1.2158× |
| dW throughout | 0.48915 | 0/3 | 1.2990× | 0.45138 | 2/3 | 1.2168× |
| dX throughout | 0.48843 | 2/3 | 1.2998× | 0.44987 | 2/3 | 1.2176× |
| Both throughout | 0.48515 | 3/3 | 1.3007× | 0.44960 | 2/3 | 1.2175× |
| dW in blocks 1–2 | 0.48350 | 3/3 | 1.2986× | 0.45114 | 1/3 | 1.2168× |
| dW in blocks 5–6 | 0.48628 | 2/3 | 1.2977× | 0.45043 | 1/3 | 1.2169× |

Wins count lower native validation loss than standard NVFP4. Speed includes optimizer work. Control histories exactly matched the previous studies for standard MXFP8, standard NVFP4 and [nearest in both directions](../streams/README.md).

**AdamW.** Rounding dW scales to nearest in blocks 1–2 improved loss by 0.00992, 0.00067 and 0.00352. The mean gain of 0.00470 recovered 72% of the native gap, with paired sample standard deviation 0.00474. Accuracy rose from 85.224% to 85.388%, compared with 85.431% for MXFP8. All three seeds improved with common evaluation as well. Changing dW scales in every block increased loss on every seed. The result is sensitive to placement.

Rounding both directions in all blocks improved mean loss even though changing either side alone increased the mean. The [interaction table](effects.csv) records the difference between the joint change and the sum of the separate changes. These runs cover only three seeds, so neither an additive prediction nor a universal choice of rounding follows from them.

**Muon.** First-pair dW rounding increased mean loss by 0.00049. The lowest mean loss came from nearest in both directions throughout, with an improvement of 0.00105. Even that change worsened loss by 0.00273 on seed 743. None of the alternatives removed the fixed-token gap. The [earlier token rotation study](../../../joint_rotation/README.md) also saw mixed results with Muon.

**Performance.** Changing only the fused scale thresholds stayed within 0.22% of standard NVFP4 throughput. With AdamW, nearest in both directions cleared 1.30× in 9 of 12 paired groups and first-pair dW rounding in 2 of 12. No Muon group reached 1.30×. Peak incremental allocation for the first-pair change was 1,143 MiB with AdamW and 991 MiB with Muon, within 2 MiB of NVFP4 control. See [setup peaks and window tails](seeds.csv). The timing evidence does not support a throughput-based policy change.

## Where the updates diverge

Each of 150 replays starts at the same weights, optimizer state, random state and batch as the corresponding NVFP4 training step. The reference uses MXFP8 backward on the same NVFP4 forward. The table shows median relative L2 differences over the 33 late observations per optimizer, with the six blocks' hidden projection weights pooled within each observation. The cosine compares the two FP32 master updates.

| MXFP8 SiTU dW | Muon raw | Nesterov | Solver | Muon update | Cosine | AdamW update |
|---|---:|---:|---:|---:|---:|---:|
| None | 20.84% | 13.03% | 35.86% | 37.43% | 0.9300 | 9.06% |
| Blocks 1–2 | 20.15% | 12.58% | 30.16% | 28.84% | 0.9584 | 7.44% |
| Blocks 3–4 | 19.66% | 12.21% | 33.46% | 34.01% | 0.9423 | 8.05% |
| Blocks 5–6 | 19.97% | 12.38% | 34.47% | 35.41% | 0.9373 | 8.32% |
| Blocks 1–6 | 17.59% | 10.92% | 25.06% | 20.49% | 0.9790 | 4.96% |

The largest single-pair reduction in Muon update discrepancy came from blocks 1–2, yet these blocks had the smallest mean loss gain. A smaller immediate discrepancy is a poor basis for ranking which layers deserve higher precision here. The Muon update norm ratio stayed between 1.0000 and 1.0021 across these interventions. For the native control, changes in total length explained less than 0.01% of pooled squared disagreement. The [iteration study](../spectrum/README.md) traces the directional change through the solver.

The cheaper scale changes moved late Muon discrepancy from 37.43% to 37.30–37.46%. All dW-only changes preserved the raw attention gradients exactly. Through update 64 there were [274 Muon and 217 AdamW V-head spikes](spikes.csv) in the controls, each out of 1,440 observations. Changing SiTU dX scale rounding gave 273 and 222 respectively. The [O dY intervention](../output/README.md) removed these spikes. The early V spikes and the larger sustained SiTU update discrepancy have different causes.

## At the same estimated training time

In [the matched-time replay](clock.csv), 1,500 NVFP4 updates corresponded to 1,156–1,161 MXFP8 updates with AdamW and 1,234–1,237 with Muon. Standard NVFP4 reduced mean loss by 0.06050 and 0.02306 respectively, with accuracy gains of 1.69 and 0.59 percentage points. All six NVFP4 rounding choices beat their corresponding MXFP8 losses on each of the three seeds for each optimizer, including the check against the slowest candidate's budget. These comparisons reuse the same reference histories. They exclude compilation and preserve the original 1,500-step schedule, so MXFP8 has yet to finish its learning-rate decay.
