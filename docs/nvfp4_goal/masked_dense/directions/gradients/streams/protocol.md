# Separating RHT signs from E4M3 scale rounding

## Replay controls

The [previous study](../depth/protocol.md) measured how much of a single training update changes under a different CUDA random stream. This experiment uses the same states on the same two HOME RTX 5090s. The D512 model has six bidirectional blocks, RMS prenorm, QK RMSNorm, FP32 rotary tables, a BF16 attention core, NVFP4 projections and SiTU MLPs. Each update processes 16 × 512 masked-byte positions. AdamW and mixed Muon with AdamW keep their original settings, initialization, input stream, training masks, global clip and FP32 masters. Muon treats each QKV head and the two halves of gate/up separately.

[Replay](../../../../../../benchmarks/trace_situ_streams.py) each archived 1,500-update NVFP4 trajectory. At steps 1, 12, 96, 384, 756, 1,128 and 1,500, return to the state before the update. Copy weights, FP32 masters, optimizer counters and moments into separate graph owners. At the first update AdamW moments are allocated lazily. On a second visit to step 1 restore initial weights and zero the allocated moment buffers. Only the original NVFP4 step enters the next training state. The reference computes MXFP8 backward for the local sublayers at the same NVFP4 forward values.

[The compiler pass](../../../../../../benchmarks/situ_draw_inputs.py) makes the 18 Inductor RNG seeds explicit inputs. Inductor assigns three sites per block in reverse layer order. SiTU uses four 128-element sign vectors, then four scale grids in down dW, down dX, gate/up dX and gate/up dW order. The experiment separates the first 512 draws from the rest without changing their logical counters. The direct O and QKV backward kernels reserve their first 256 draws and use only scale rounding. Verify all 18 sites, their layouts and order. Each corner changes one or more of the following four groups across the six blocks.

| Bit | Group |
|---:|---|
| 1 | SiTU RHT16 signs shared by the two operands of each contraction |
| 2 | SiTU stochastic E4M3 gradient scale rounding |
| 4 | O projection stochastic gradient scale rounding |
| 8 | QKV projection stochastic gradient scale rounding |

Use the previous eight independently seeded CUDA streams in four disjoint pairs. In every pair, bit 0 for a group selects the first stream and bit 1 selects the second. Test all 16 combinations including both original streams. Eight unmodified combinations per state must reproduce all archived norm, maximum and difference statistics exactly for each of 28 logical matrices per block. Check the original training history on every step and invariant forward loss and accuracy on every intervention. In the last block, attention rounding must leave all three raw MLP weight gradients bitwise identical. The archive covers 2,688 single-step interventions across 42 model states. The observations are correlated within a training run.

## Measuring contributions

Let Y(m) be a gradient or update under mask m and R the fixed MXFP8 backward reference. For a subset S of the four groups, define the resampling cost J(S) as half the average of ‖Y(m) − Y(m XOR S)‖² over masks and pairs. Divide J(all) by the average squared disagreement with R to estimate the random share. Under independent draw groups J(all) estimates the sum of componentwise variances at fixed state. The earlier eight-draw table uses a sample variance and medians. Here the costs use all 16 corners and arithmetic means across states, so small differences are expected.

The [report](../../../../../../benchmarks/report_situ_streams.py) splits J(all) by averaging marginal costs over all 24 orders of adding the four groups. This Shapley allocation shares interactions. The columns ending in _alone give J({i}) / J(all) and include all interactions involving group i. Those columns can sum above one. The _main columns are 1 − J(all except i) / J(all). The _of_error columns divide the allocated contributions by total squared disagreement with R. None of these fractions assign validation loss to a particular random source.

The archive retains squared Walsh contrasts for each matrix. For subset T the contrast is the average of Y(m) − R with sign given by the parity of the intersection of m and T. Flipping S reverses exactly those contrasts whose intersection with S has odd size. Orthogonality gives J(S) as twice the sum of their squared norms. By symmetry a contrast of odd degree shares its contribution equally among its members. Even-degree contrasts have zero net change from the empty to full subset. The tests independently recompute all 16 costs and all 24 orders on multivariate samples. Every replay must also satisfy Parseval's identity against the direct squared errors.

The [samples](samples.csv) pool matrix energies within each region before computing fractions. The [summary](shares.csv) reports separate means for the three initial states and the 12 states from steps 384 through 1,500. No random resampling occurs across different batch contents or weights within a comparison.

## Learning and timing

The [training study](../../../../../../benchmarks/masked_situ_streams.py) changes the SiTU backward rule throughout the model. The control repeats 105 updates and two validations exactly before reusing the archived 1,500-step history. Five separate treatments train for 1,500 steps each, across both optimizers and three seeds. Every treatment checks identical initial forward loss and accuracy, initial parameters, token and validation hashes, final CUDA RNG position, finite updates and optimizer state. A separate generator seeded by 100000 plus the model seed supplies a fixed 4 × 128 sign table per layer.

| Treatment | Meaning |
|---|---|
| nn | Fresh signs and stochastic scale rounding |
| fixed | Freeze the four sign vectors per layer |
| fixed_dx | Freeze the down and gate/up input-gradient signs only |
| fixed_dw | Freeze the down and gate/up weight-gradient signs only |
| plain | Keep RHT16's Hadamard transform with all signs positive |
| nearest | Keep fresh signs and round SiTU gradient scales to nearest, breaking exact ties toward the smaller positive scale |

The original SiTU scales use stochastic rounding by comparing a uniform draw to the fractional position between neighboring E4M3 codes. The nearest case sets the threshold to 0.5. The element payload codec and all attention rounding remain unchanged. The held evaluation uses 19,712 masked targets. Late averages its last four evaluations. Extra uses 157,696 separate targets at step 1,500. The common readout uses MXFP8 throughout the affected linears for every set of learned weights.

For reproduction, use the [HOME environment](../trace/protocol.md), with opt=adamw on GPU 0 and opt=muon on GPU 1. Run the first three commands in a fresh output directory for each optimizer. Keep each board isolated during timing. Run the report once after both have finished.

```bash
python -P -m benchmarks.trace_situ_streams "$opt" "$out"
python -P -m benchmarks.masked_situ_streams "$opt" "$out"
python -P -m benchmarks.verify_situ_streams "$opt" "$out"
python -P -m benchmarks.report_situ_streams --root "$out"
```

The [optimized timing implementation](../../../../../../benchmarks/verify_situ_streams.py) uses the paired eviction hint and [inline stochastic rounding](../../../refresh/rounding/README.md) on all NVFP4 variants. Every backward graph must transform six SiTU and 12 attention projection RNG sites. For fixed choices the compiler redirects the selected sign consumers to a persistent per-model table. For nearest it embeds the 0.5 threshold directly in each CuTe partner pack. The training reference materializes the thresholds separately. The optimized implementation must match each reference history through step 524. All NVFP4 variants must preserve the same CUDA RNG state at five validation boundaries.

Each board compares seven training variants at seed 741 using 12 warm updates followed by four interleaved groups, four observations per arm per group and 32 complete updates per observation. Each pair follows ABBABAAB, BAABABBA, BAABABBA, ABBABAAB or its complement. There is a four-second gap between groups. The speedup uses the reciprocal of the median test-to-control time ratio across groups. Each group uses median wall times. The measured interval includes the full training update and excludes compilation, validation and gaps. Memory reports the incremental peak allocation during each arm's setup. These timings give an estimate for one shape and seed.
