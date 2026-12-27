# Encoder interfaces with residual Muon

**The stack baseline uses no learned interfaces.** Keep direct token lookup and the tied vocabulary classifier after final RMSNorm. Holding that architecture fixed makes kernel and optimizer comparisons easier to interpret. Arm C is the corresponding control within this study.

G had the lowest mean validation and held-out loss. Adding a nonlinear output head to G increased held-out loss on all three seeds. The learned interfaces remain opt-in experiments.

The [recipe](sparse_optimizer_study.md#follow-up-on-encoder-interfaces) and [per-run data](sparse_interface_results.csv) cover 21 completed runs. Each used 3,000 steps and 92.16M input tokens. Within each seed, shared initialization, sample order, mask streams and validation inputs matched. Every final checkpoint used the same 32,351 masked bytes from 420 unseen documents with sequence routing. Loss is in nats per masked byte. C and E are fresh controls using the same table projection and supervised head implementation as the other arms.

## Final results

| Arm | Input | Output after RMSNorm | Loss 841 | Loss 842 | Loss 843 | Mean loss | Mean accuracy | Val loss | Training kTok/s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| C | Direct | Tied | .37096 | .35952 | .35130 | .36059 | 89.31% | .49840 | 531.6 |
| E | Linear | Linear | .34942 | .33959 | .38185 | .35695 | 89.37% | .49300 | 529.3 |
| F | Norm + linear | Linear | .35199 | .34144 | .38267 | .35870 | 89.35% | .49566 | 528.4 |
| G | Norm + SwiGLU | Linear | .34418 | .35429 | .35149 | **.34998** | **89.58%** | **.48310** | 528.0 |
| H | Linear | SwiGLU | .36448 | .36921 | .35373 | .36247 | 89.38% | .50531 | 524.6 |
| I | Norm + SwiGLU | SwiGLU | .35647 | .35639 | .35765 | .35684 | 89.49% | .49377 | 525.8 |
| J | Direct | Untied | .35227 | .36038 | .36055 | .35773 | 89.33% | .49556 | 530.3 |

Quality averages give each seed equal weight. For speed, average training throughput within each 5090 first, then weight the two GPUs equally to account for uneven assignments. These are training observations with concurrent runs on the other GPU. Sub-percent differences need a dedicated timing comparison.

## What changed the result

- **Output head.** Switching G to I raised loss by .01229, .00211 and .00616 in seed order. On a linear input, switching E to H also raised mean loss by .00552, but H won on seed 843. These are end-to-end results. A frozen linear probe would be needed to test the separability of intermediate features directly.
- **Input interface.** F lost to E on all seeds by a small margin. G improved on F by 2.43% on average and won two seeds. The benefit emerged late. At step 1,000 G still trailed E in mean validation loss (.8139 versus .7995). At step 2,000 G led (.6045 versus .6147).
- **Sensitivity to seed.** E won on seed 842. On 843 it fell behind G in all 28 held-out routing groups, and lagged on training and validation as well. With only 841 and 842 the mean would favor E by .00473. Keep 843 in the comparison. It illustrates the uncertainty with three seeds. I had the smallest observed held-out loss range (.00126), while G had better loss on every seed.
- **Tying.** J finished within .00078 mean loss of E, with large paired reversals. The final data do not establish whether untying explains E's small mean gain over C.

## What the probes show

Across seeds, the leading singular direction accounted for 62.5% of the uncentered input table's squared Frobenius norm in E versus 21.3% in G. This measures concentration. It does not establish a mechanism for quality. J had even less concentration (8.1%) and trailed G.

For each seed, divide the gradient norm just before the learned output projection by the gradient norm just after it on the fixed validation probe. G averaged 1.77× versus I at 2.40×. The classifier-side gradients were similar before backpropagating through those projections. The SwiGLU head passed a larger gradient into the final normalized state. This does not identify the cause of the loss gap or measure the Muon update directly.

The RMS entering the classifier averaged 1.40 for G and 2.04 for I. Both head type and initialization changed in this comparison.
