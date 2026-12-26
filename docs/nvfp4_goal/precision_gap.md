# What closes the NVFP4 training gap?

The best general optimizer change was splitting QKV by head. The strongest evidence for a precision-specific improvement came from expensive forward correction. We have yet to demonstrate an equally effective single-product replacement on the current decoder.

## How large is the gap?

[Four-seed training study](tail/precision/head_muon/README.md) · [Interactive training curves](tail/precision/head_muon/index.html) · [Paired estimates](tail/precision/head_muon/means.csv)

The current reference is a 16-block, width-512 TinyStories byte decoder with five-step, per-head QKV Muon, Nesterov, separate gate and up updates, AdamW on the remaining non-Muon parameters, RMS prenorm, QK norm and FP32 RoPE. The precision labels apply to the QKV, output and SiTU linears in both passes. Causal attention itself is BF16 SDPA. Each of four paired seeds saw the same 12.288M targets. The losses are nats per target averaged over the last five evaluations.

| SiTU | QKV and O | Native loss | Native accuracy | Common BF16 loss |
|---|---|---:|---:|---:|
| MXFP8 | MXFP8 | 0.766266 | 76.277% | 0.766109 |
| NVFP4 | MXFP8 | 0.770050 | 76.200% | 0.768664 |
| NVFP4 | NVFP4 | 0.773651 | 76.108% | 0.771124 |

- The native NVFP4 gap is +0.007385 loss, about 0.74% higher byte perplexity, and −0.169 percentage points of accuracy. All four seeds favored MXFP8. The paired 95% interval for loss is +0.00310 to +0.01167.
- Moving SiTU first added 0.003784. Changing QKV and O next added 0.003601. This is one order of changes. Different rounding streams, interaction and seed uncertainty preclude interpreting the two increments as independent causal shares. The NVFP4 SiTU pair uses aligned stochastic draws. The complete MXFP8 model has a different draw budget.
- With the learned weights fixed, switching both evaluations to BF16 leaves +0.005015, or 68% of the native gap. About 0.00237 of the difference is therefore sensitive to evaluation arithmetic. The remaining difference persists in what the models learned. Both passes affect learning.
- The gap is largest early. The [five-score windows](tail/precision/head_muon/curves.csv) ending at 500, 1,000, 1,500, 2,000, 2,500 and 3,000 updates gave +0.03721, +0.01233, +0.00874, +0.00656, +0.00848 and +0.00739. Extrapolating a steady decline would be unwarranted.

## Interventions

| Change | Measured outcome | Interpretation |
|---|---|---|
| [Per-head QKV Muon](tail/precision/head_muon/README.md) | Late loss improved in 12 of 12 comparisons across three recipes and four seeds. Full NVFP4 improved by 0.00460 and full MXFP8 by 0.00493. | Keep it for both controls. The early gap shrank from 0.04925 to 0.03721 by step 500. The late gap was 0.00706 before and 0.00739 after. |
| [Correct both activation and weight errors](projection_direct/forward_correction/README.md) | In the earlier six-block projection study, the NVFP4 loss of 0.80150 became 0.79589 versus 0.79592 for MXFP8 projections. | Strong evidence that forward distortion matters. This required two extra products on top of the original. The endpoint loss bound still missed the margin. |
| [Correct V and O together](projection_direct/forward_correction/selective/README.md) | Retained 95% of the late improvement in that same study. V alone recovered 20%. O alone recovered about 12%. | The interaction is promising. Measured [projection forward cost](projection_direct/hadamard_fit/README.md) was 2.51–2.53× ordinary NVFP4. |
| [4/6 scale choice](tail/grid/README.md) | In the two-seed longer test, late loss fell from 0.78197 to 0.77860 versus /6. Extra MXFP8 V/O/down in the last four blocks gave 0.77956 with 4/6. | Keep 4/6. The late-layer rescue overlapped with it on this particular schedule. |
| [Residual scaling and initialization](tail/README.md) | In the eight-block screen, LayerScale at 0.005 increased late loss by 0.12876. Calibrating the initial branch RMS reduced the penalty to 0.00970. Smaller O/down initialization helped at step 100 and lost by 1,000. | Multiplying the raw branch by 0.005 produced RMS 0.00007 on the first attention branch. Normalizing it before scaling yielded 0.00499. Sandwich RMSNorm with FP32 residuals helped in some eight-block runs and lost at 16 blocks. |
| [Three Muon iterations](projection_direct/updates/README.md) | The six-block projection gap fell from 0.00511 to 0.00159 at step 3,000 because MXFP8 degraded more. Both formats lost on every seed despite about 10% more throughput. | Require the candidate to improve its own loss as well as narrow the gap. |
| [8+2 after block 1](tail/precision/head_hybrid/README.md) | Raw and RMS-matched updates gave full gaps of 0.00799 and 0.00652. Both changes in gap had intervals spanning zero. | Five steps remain the control. Applying 8+2 to all Muon weights increased step time by about 20%. The all-matrix case was timed only. |
| [MXFP8 warmup](tail/precision/warmup/README.md) | The large early advantage was gone by 2,000 updates. | An early rescue alone was insufficient. |
| [Neighboring scale codes for QKV and O](published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/neighbors/README.md) | The four-block E128 study reduced late fixed-token loss by 0.00106 with AdamW and 0.00022 with Muon. All three AdamW seeds improved, as did one Muon seed. | Synthetic projection error fell 6.6%. Mean common BF16 loss at equal GPU time worsened by 0.00008 and 0.00002 respectively. Keep ordinary 4/6. |
| [Projection rotations and EDEN](projection_direct/hadamard_fit/README.md) | RHT128 with 4/6 improved mean late loss by 0.00068. EDEN variants trailed ordinary 4/6. [RHT16](projection_direct/rotation/README.md) lost under common BF16 on all seeds. | No reliable single-product replacement. This result concerns projection forward, not the SiTU backward recipe. |
| [Scale refitting with nearest rounding](projection_direct/duration/README.md) | A 600-step advantage of 0.00158 turned into a 3,000-step deficit of 0.00346. | Keep stochastic backward scale rounding. |
| [Norm and sink variants](stabilization/README.md) | The 126-run sparse screen found no consistent reduction across AdamW and Muon. | Keep RMS prenorm and QK norm. The short sparse result does not exclude effects on other architectures. |
| [Upgrade final O backward](tail/precision/directions/README.md) | Closed 93% of the anomalous final branch RMS gap. Late loss rose 0.00223 and accuracy fell on all four seeds. | Matching activation magnitude alone is a poor selection rule. |
| [Raise first QKV dW precision](tail/precision/first_dw/README.md) | Mean late loss rose 0.00073 with BF16 and 0.00100 with MXFP8. Each improved one seed out of four. Both paired intervals include zero. | Even the largest measured local update error gave no clear benefit when targeted in isolation. |
| [Recompute SiTU dW in BF16](tail/precision/situ_dw/README.md) | All four seeds improved late loss. The mean gap fell from 0.00739 to 0.00521. Under common BF16 evaluation it fell from 0.00501 to 0.00295. | A useful diagnostic for training quality. The extra local recomputation is expensive. [Using the original preactivations](tail/precision/step_loss/saved/README.md) lost most of the early down dW benefit. |
| [Expand gate/up scales and compensate attenuation](tail/precision/step_loss/gate/README.md) | Aligned gain reached 99.95%. Mean late loss improved by 0.00035 with a 95% interval for the change of [−0.00245, +0.00176]. Layer forward latency grew by 5–7%. | Keep 4/6. Restoring the average aligned component left 13% relative error in the gated product. |
| [Selective MXFP8 forward](tail/precision/mixed/README.md) | Keeping backward in NVFP4, gate/up alone recovered 24.6% of the mean native gap, V and O recovered 30.9%, and both together recovered 27.7%. | The two separate interventions each helped four seeds. The combined gain varied substantially with training duration. The clearest V/O benefit appeared early and persisted under common BF16 evaluation. |
| [Double the batch](tail/precision/batch/README.md) | At 8K, relative gradient error was 33.85% versus 33.43% at 4K. Relative Muon update error fell from 31.84% to 27.30%. The late loss penalty changed by +0.00209 with a paired interval of [−0.00110, +0.00528]. | Halving optimizer steps at fixed LR and data worsened both controls. A more accurate single update did not suffice to recover the lost steps. |

### Longer runs and equal time

The [8K extension](tail/precision/batch/horizon/README.md) kept the 150-step warmup and original data order. The mixed V/O forward recipe was 0.00490 worse at equal data and 0.00062 better at projected equal time. Its advantage grew to 0.00264 with common BF16 evaluation. Each result is the mean across four seeds and the last five evaluation points. The small equal-time native gain varied with the stopping point. The new holdout is eight times larger than the original. The remaining question is whether the readout advantage transfers to MXFP8 and independent training orders.

## What the measurements explain

**Forward error affects more than final scoring.** For a linear layer, write X and W as their decoded versions plus errors. Two first-order terms are missing from the low-precision output, one carrying the activation error through the decoded weight and one carrying the weight error through the decoded activation. The expensive correction approximates both. It improved common BF16 validation even with the NVFP4 backward algorithm held fixed. A changed forward pass also changes the incoming loss derivatives, so this does not isolate a purely additive error in logits.

**Precision effects depend on the training window.** In the earlier [direction comparison](tail/precision/directions/README.md) with whole-matrix Muon and fixed NVFP4 SiTU, the forward and backward contributions to the projection loss gap were 0.02455 and 0.00636 early, then 0.00133 and 0.00095 late. The late difference is small relative to seed variation. Aligning random draws alone moved the late joint comparison from 0.00421 to 0.00228. These magnitudes explain why short or unaligned sweeps often changed rank.

**The optimizer changes the local effect of gradient error.** In the [six-block single-step test](projection_direct/updates/README.md), switching dW alone from MXFP8 to NVFP4 gave a median 11.3% gradient difference. It fell to 3.5% in momentum, rose to 6.3% after Nesterov and reached 20.7% after five Newton–Schulz iterations. This measures how two updates differ at one point. Either update can contain useful information.

At identical inputs, derivatives and momentum on head-wise NVFP4 checkpoints, using per-head matrices reduced one-step NVFP4 update error from 22.65% to 13.97%. Smaller blocks remove cross-head Gram terms and normalize each head independently. The effective update RMS also rose from 0.1719 to 0.1821 on the BF16-gradient reference. During actual NVFP4 training, clipping fell from 59.75% to 44.24% of steps. The experiment cannot separate these mechanisms. Both precisions benefited.

**The first block is a special case.** There were 43 distinct token IDs in the diagnostic batch. With RoPE after projection, the same ID gives the same first QKV input. Thus the exact product dYᵀX has rank at most 43 before rounding. The [training token audit](tail/precision/head_muon/distinct_tokens.csv) found fewer than 64 distinct IDs in 2,991 of 3,000 batches. This bound does not apply to momentum across steps. It motivates testing whether the first gradient is important. It does not establish the cause of high update error.

## What remains unresolved

- QK norm reduces sensitivity to changes in magnitude. V transports content and O adds it back to the residual. This suggests a reason for joint V/O sensitivity, but the six-block correction study cannot establish why their interaction was so large or whether it transfers to the head-wise model.
- Lower local error, lower clipping and better update RMS can accompany better learning. None of them alone predicts the final gap. We have no measurement that separates persistent directional bias from accumulated stochastic error over the full training history.
- The [attention readout](tail/precision/directions/README.md) measured only +0.00016 to +0.00043 when swapping the core on trained weights. The training gap here arises with the same BF16 attention core on both sides. How fully MXFP8 attention training interacts with these linears remains open.
- The [dense and sparse controls](factorial/README.md) gave different optimizer-dependent gaps. The earlier 82M MoE had a final penalty of 0.00142 with AdamW and 0.00647 with Muon. Both dense penalties exceeded 0.010. The [combination of four routed outputs](tail/grid/experts/README.md) on Muon checkpoints had 33% of the error variance of the strongest expert alone. The router weights sum to one, and the errors across experts had little cross-correlation. These data do not support blaming the MoE gap on summation alone. The effects of longer training, larger vocabularies, batch size in routed models and routing sparsity still need matched experiments.

## Which changes improve an actual training step?

The [2,304-update probe](tail/precision/step_loss/README.md) replayed the four matched NVFP4 seeds at steps 500, 1,500 and 2,800. V and O forward together gave the largest mean early improvement among individual layer groups. The effect varied across seeds. Replacing SiTU dW with the BF16 reference helped all four seeds at both earlier checkpoints. The late effect was near zero. [Compare checkpoints and training](tail/precision/step_loss/index.html).

For signed steps added to the weights, the first-order change in probe loss is the dot product of the probe gradient with the difference between the two steps. A large update error can have a tiny dot product if the error is mostly perpendicular to the probe gradient. The prediction agreed with the sign of the actual loss change in 81.5%, 69.3% and 58.4% of comparisons, respectively. Repeated draws often varied by more than the late mean change. One-step sensitivity alone cannot establish convergence.
