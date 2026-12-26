# Where the masked-byte loss gap shows up

[E32 backward switches](masked_e32/gradients/README.md) on 157,696 additional held-out targets recovered 95% of the AdamW gap and 76% of the Muon gap by replacing all local derivatives with MXFP8 while retaining NVFP4 forward. Replacing only routed expert weight gradients made all six runs worse.

[Three-seed gradient traces](masked_dense/directions/gradients/trace/README.md) separate the immediate changes at fixed weights from divergence over training. [Muon interventions](masked_dense/directions/gradients/roles/README.md) compare V, O, Q/K and SiTU.

[SiTU operand replay](masked_dense/directions/gradients/source/README.md) found that changes in matrix length explained only 0.043% of squared Muon update disagreement in the late D512 samples. Using the original input for gate/up dW reduced the relative update difference for those weights from 40.0% to 32.5%. The learning effect varied across seeds.

[Separating the passes at D512](masked_dense/directions/README.md) shows a persistent Muon penalty from NVFP4 backward after the early forward penalty fades. Changing the local backward path to MXFP8 lowered native loss in all three Muon seeds on each validation window. AdamW varied by seed.

[D512 precision switches](masked_dense/precision_tail/README.md) test when the difference arises. On a second window, changing just the evaluator recovered 0.00506 of the 0.00539 Muon loss improvement seen from ending with 12 MXFP8 updates.

**The NVFP4 readout raised loss in all 96 comparisons on the same learned weights.** Four encoders, two optimizer recipes and three seeds give 24 training pairs. Each pair has four common checkpoints at updates 384, 756, 1,128 and 1,500. The checkpoints are correlated. They show consistency across training and do not count as 96 independent runs.

Loss is cross-entropy in nats per hidden validation byte. Positive differences favor MXFP8. The table gives three-seed means at step 1,500 for each recipe.

| Encoder | Optimizer | Native Δ | Common MXFP8 Δ | Readout Δ | Accuracy Δ, pp |
|---|---|---:|---:|---:|---:|
| [Dense D512](masked_dense/d512/curves.csv) | AdamW | +0.00672 | +0.00349 | +0.00323 | −0.157 |
| Dense D512 | Muon + AdamW | +0.01303 | +0.00944 | +0.00360 | −0.561 |
| [Dense D1024](masked_dense/d1024/curves.csv) | AdamW | +0.00773 | +0.00664 | +0.00109 | −0.032 |
| Dense D1024 | Muon + AdamW | +0.01423 | +0.01153 | +0.00270 | −0.362 |
| [E32](masked_e32/per_sample/scores.csv) | AdamW | +0.01401 | +0.01095 | +0.00306 | −0.352 |
| E32 | Muon + AdamW | +0.01093 | +0.00529 | +0.00564 | −0.521 |
| [E128](masked_e128/curves.csv) | AdamW | +0.00092 | −0.00081 | +0.00173 | +0.014 |
| E128 | Muon + AdamW | +0.00778 | +0.00423 | +0.00355 | −0.269 |

- **Native Δ** compares NVFP4 training and validation against MXFP8 training and validation. Accuracy uses this comparison too.
- **Common MXFP8 Δ** compares both sets of learned weights in the same MXFP8 validation graph. It measures how training changed the final model as seen through that graph. It includes interactions between the weights and the evaluation format.
- **Readout Δ** holds the NVFP4-trained weights fixed and changes evaluation from MXFP8 to native NVFP4. The two terms sum to the native loss gap before rounding. The switch includes all affected projections and any consequent changes to expert selection. These training graphs use different packing from the frozen inference benchmarks.

Muon plus AdamW had higher native NVFP4 loss on 12 of 12 final pairs. The difference persisted in 11 of 12 with common evaluation. The readout accounts for about 19–28% of each dense Muon mean gap and 46–52% on the routed models. With AdamW, 8 of 12 final comparisons favored MXFP8. The E128 AdamW mean is especially sensitive to seed, with two individual NVFP4 wins.

The E128 Muon gap narrowed during training. Its three-seed mean went from +0.04035 at step 384 to +0.01485 at 756, +0.01124 at 1,128 and +0.00778 at 1,500. Of the final +0.00778, about +0.00355 came from evaluation. These trajectories end at 1,500 steps.

All comparisons match the training tokens, masks, initialization and learning rate schedule within a pair. E128 uses 32,768 positions per step and 78,848 validation targets. The other encoders use 8,192 and 19,712. The study cannot assign the differences to sparsity alone. At [matched training time on E128](masked_e128/README.md#same-training-time) the faster NVFP4 models reached lower loss in all six comparisons. [Dense matched-time results](masked_dense/README.md#training-time-and-checkpoint-sensitivity) varied by model and checkpoint.

Rebuild the [paired statistics](masked_penalty.csv) with `python -m benchmarks.report_masked_penalty`. Each row includes the sample standard deviation and count of positive differences across seeds 741–743 for each term.
