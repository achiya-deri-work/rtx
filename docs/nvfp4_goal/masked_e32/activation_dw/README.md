# Does preserving X in the first two blocks improve E32 training?

[Interactive comparison](index.html) · [Protocol and reproduction](protocol.md) · [Summary](summary.csv) · [Individual seeds](seeds.csv) · [Paired changes](pairs.csv) · [Interactions](interactions.csv)

**Keep the current dW policy.** Preserving the input to O improved mean Muon loss in this E32 experiment. The effect depended on the seed and validation window, and it raised AdamW loss. Preserving both V and O inputs gave a smaller Muon benefit and hurt all three AdamW seeds. Improving just the incoming gradient pack for dX remains the more promising practical option.

## Matched learning

For a projection Y = X Wᵀ, the weight gradient is dW = dYᵀ X. X is the normalized block input for V and the attention output before projection for O. We changed only these four weight gradients in blocks 1 and 2. The decoded control and the next five rows share the same FP32 multiplication and BF16 gradient writeback. Restoring an operand uses its original BF16 value. The last row is the [earlier dX packer](../selective_dy/README.md) in all six blocks, measured again on the new validation window.

The table shows mean loss in nats per masked byte on 315,392 held-out targets after 1,500 updates. Values are paired across seeds 741–743 under each optimizer. Negative changes favor the trial. Wins compare with standard NVFP4.

| Policy | AdamW loss | Δ | Wins | Muon loss | Δ | Wins |
|---|---:|---:|---:|---:|---:|---:|
| Full MXFP8 | 0.47360 | −0.01106 | 3/3 | 0.43948 | −0.01238 | 3/3 |
| Standard NVFP4 | 0.48467 | — | — | 0.45187 | — | — |
| Decoded control | 0.48543 | +0.00076 | 2/3 | 0.45299 | +0.00112 | 1/3 |
| Restore X at V | 0.48741 | +0.00275 | 1/3 | 0.44988 | −0.00199 | 3/3 |
| Restore X at O | 0.48705 | +0.00239 | 0/3 | 0.44811 | −0.00376 | 2/3 |
| Restore X at V and O | 0.49360 | +0.00894 | 0/3 | 0.44983 | −0.00204 | 2/3 |
| Restore dY at V and O | 0.48774 | +0.00308 | 1/3 | 0.45293 | +0.00107 | 2/3 |
| Restore X and dY at both | 0.48745 | +0.00278 | 2/3 | 0.45258 | +0.00072 | 2/3 |
| Two-choice QK and O dX | 0.48071 | −0.00396 | 3/3 | 0.44885 | −0.00302 | 2/3 |

### What the paired controls tell us

- **O has the strongest mean Muon signal.** Compared with the decoded control, restoring its X lowered mean loss by 0.00488 with paired standard deviation 0.00592. Compared with standard NVFP4 the gain was 0.00376, or 30% of the gap to full MXFP8. It fell to 0.00100, or 8%, on the prior 157,696-target window. The gain on the new window remained 0.00331 with a common MXFP8 evaluator.
- **V is sensitive to the readout.** Restoring its X beat standard NVFP4 on three Muon seeds on the new window. Only one seed improved with a common MXFP8 evaluator, and only one improved on the prior window. Restoring V together with O raised mean Muon loss by 0.00172 relative to O alone.
- **The optimizer changes the outcome.** Under AdamW, restoring both inputs raised mean loss by 0.00817 against the decoded control. Restoring dY as well recovered 0.00615 of that regression. For Muon, that additional change raised loss on every seed by 0.00276 on average.
- **The practical dX change generalized partially.** It recovered 36% of the AdamW gap and 24% of the Muon gap on the new window. Mean accuracy rose by 0.115 and 0.080 percentage points. Under common MXFP8 evaluation, loss improved by 0.00359 and 0.00244. The earlier 6/6 wins on the previous window became 5/6 here. Seed 742 with Muon changed from a 0.00038 gain to a 0.00211 regression. These are the same training seeds evaluated on new examples.

The 18 full MXFP8, native NVFP4 and dX controls matched their original 27,000 update records and previous readouts exactly. Training used RMS prenorm, QK RMSNorm, bidirectional BF16 attention and per-sample Sinkhorn with pooled quotas and repair. The diagnostic graph computes extra products. These runs establish no throughput gain for preserving an input.

## Stability

In the final 250 updates, the mean of per-seed median pre-clip gradient norms was 3.15 with native Muon, 3.18 with O input preservation and 3.23 with full MXFP8. All three clipped over 99% of updates. The corresponding AdamW norms were 0.93, 0.94 and 0.93. We saw no sustained increase in the global gradient norm from the interventions. [Training intervals](training.csv) · [Validation checkpoints](checks.csv)

Even the decoded control diverged in at least one logged metric from native NVFP4 at step 2 on every Muon seed and steps 8–10 with AdamW. This tracks the first change in training loss, accuracy or gradient norm. A change to an individual gradient can occur earlier. Switching the multiplication alone moved final AdamW loss between −0.00412 and +0.00783 relative to native on the new window. Three seeds cannot reliably rank small changes.

## The actual optimizer confirms the local mechanism

The replay starts each alternative from the same native NVFP4 model, input, clip policy, optimizer state and random draws. The reference uses both original operands for V and O dW in blocks 1 and 2. Other backward computations still use the standard NVFP4 recipe. Each alternative recomputes its own global clip factor and takes an actual optimizer step. This is a different reference from the earlier [all-MXFP8 backward comparison](../v_weight/README.md).

The table reports median relative L2 error in percent across 12 late combinations of seed and training step. We pool the two blocks before taking the relative norm. The Nesterov column is reconstructed from measured gradients and new momentum. The final column measures the change to the FP32 master weights, including weight decay. [Stage summaries](stages.csv) · [All sampled states](states.csv)

| Optimizer | Site | Restored at V and O | Raw dW | Nesterov | Master update |
|---|---|---|---:|---:|---:|
| Muon | V | Native | 6.85% | 5.05% | 45.01% |
| Muon | V | X only | 4.92% | 3.57% | **18.95%** |
| Muon | V | dY only | 4.79% | 3.51% | 42.16% |
| Muon | O | Native | 10.09% | 6.70% | 39.93% |
| Muon | O | X only | 7.36% | 4.84% | **10.27%** |
| Muon | O | dY only | 6.96% | 4.61% | 38.85% |
| AdamW | V | Native | 9.08% | — | 4.70% |
| AdamW | V | X only | 6.75% | — | 3.49% |
| AdamW | V | dY only | 6.06% | — | 3.17% |
| AdamW | O | Native | 11.08% | — | 4.93% |
| AdamW | O | X only | 7.83% | — | 3.53% |
| AdamW | O | dY only | 7.80% | — | 3.43% |

**Muon reversed the ranking between the raw gradient and the master update.** Restoring dY left less raw error in 11 of 12 V states and 12 of 12 O states. Restoring X produced the closer Muon update in all 12 states at each site. AdamW favored restoring dY in all 12 update comparisons at both sites. Each optimizer follows its own training trajectory. These observations share three seeds.

The native Muon update norm ratios were 0.999 for V and 1.016 for O. Cosines were 0.899 and 0.922 respectively. This is mainly a change in direction. The [previous solver replay](../v_weight/README.md) traced amplification to the final Newton–Schulz iterations. The current experiment identifies which operand contributes more to that sensitivity. It does not establish that the same fraction of held-out loss comes from this discrepancy.

All 42 sampled states passed the untargeted-gradient, forward, RNG and return-to-baseline checks. The maximum relative difference between decoded and native gradient rows across the 168 sampled matrices was 0.0088%. The [protocol](protocol.md) documents the rejected initial attempt and the graph lifetime check.

**Decision.** Keep dW and both optimizer recipes unchanged. Preserving both X operands made the Muon step much closer to the local reference, but validation loss improved less than with O alone and got worse under AdamW. The [dense transfer experiment](../../selective_dx/README.md) tests the inexpensive dX policy on two other architectures and three fresh seeds.
