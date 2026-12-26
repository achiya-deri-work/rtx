# When does backward precision affect learning?

[Interactive training and solver comparison](index.html) · [Protocol and reproduction](protocol.md) · [Summary](summary.csv) · [Paired seeds](seeds.csv) · [Gradient location](location.csv) · [Solver stages](spectrum.csv) · [Whole-update timings](timing.csv)

**Muon amplifies changes in gradient direction. The early spikes in V have a different cause, and removing them explains little of the final validation gap.** In this bidirectional E32 model the strongest individual branch to investigate is the attention projections. The routed experts dominate immediate update differences, yet switching the entire expert backward to MXFP8 has a much smaller effect on loss.

## When the precision change matters

We ran 36 new training comparisons from initialization, using the [previous matched controls](../gradients/README.md). Each cell gives mean loss in nats per masked byte over seeds 741–743 and the number of seeds beating the standard NVFP4 run. Each run sees 12.288M positions over 1,500 updates. Validation uses the same 157,696 held-out targets. Forward stays NVFP4 except in the first row.

| Where MXFP8 is used | AdamW loss | Wins | Muon + AdamW loss | Wins |
|---|---:|---:|---:|---:|
| All four linear groups, forward and backward | 0.46687 | 3/3 | 0.43158 | 3/3 |
| None | 0.47795 | — | 0.44403 | — |
| All backward throughout | 0.46740 | 3/3 | 0.43455 | 3/3 |
| All backward at steps 1–64 only | 0.47155 | 2/3 | 0.44290 | 2/3 |
| All backward from step 65 | 0.48030 | 1/3 | 0.43479 | 3/3 |
| QKV and O backward throughout | 0.47118 | 2/3 | 0.43816 | 3/3 |
| Shared and routed SiTU backward including score derivatives throughout | 0.47944 | 1/3 | 0.44283 | 3/3 |
| Only O input gradients at steps 1–64 | 0.47756 | 2/3 | 0.44267 | 2/3 |
| Only routed weight gradients at steps 1–64 | 0.48174 | 1/3 | 0.45109 | 0/3 |

For Muon, switching after step 64 recovered **97.6% of the mean improvement from switching backward throughout**. The denominator is 0.00947, the benefit of the full backward switch. Compared with the 0.01244 gap to full MXFP8 training, the delayed switch recovered 74.3%. All three seeds also improved under a common MXFP8 evaluator and on the original smaller validation window. Early-only protection recovered 11.9% of the mean backward benefit and gave a slight regression on the smaller window.

AdamW behaved differently. Early protection recovered 60.7% of the mean backward benefit but results ranged from −0.01801 to +0.00412 relative to standard NVFP4. The delayed switch raised mean loss by 0.00234. The data support different sensitivity to timing across these two recipes, with substantial uncertainty for AdamW.

The attention intervention changes dX and dW of QKV and O together, with the same BF16 attention core. It recovered 62.0% of the Muon backward benefit. Switching both SiTU branches including the selected-score derivative recovered 12.6%. Their individual gains fall short of the joint gain by 0.00241. Individual effects depend on what else changes. The experiments cannot attribute the attention benefit to any one weight matrix.

## What happened to V and O?

On the same pre-update state, replacing O's input derivative changes the gradient entering the attention core. For A = P V and Y = A Wᵀ, this path computes dA = dY W, then dV = Pᵀ dA. O's own weight gradient dW is a separate calculation.

| Raw V weight gradients, sampled steps 1–64 | AdamW | Muon |
|---|---:|---:|
| Instances above 1.10× reference norm | 237 / 1,440 | 273 / 1,440 |
| After replacing QKV dW | 244 | 283 |
| After replacing O dX | 0 | 0 |
| Squared difference remaining on the original flagged heads after changing QKV dW | 99.4% | 100.3% |
| Squared difference remaining after changing O dX | 1.0% | 2.0% |
| Crossings at sampled steps 96–1,500, native | 0 / 2,160 | 0 / 2,160 |

The spike is relative. In the [Muon timeline](../gradients/timeline.csv), the reference V gradient norm fell from 0.543 at update 1 to 0.106 at update 32. The NVFP4 norm also fell, from 0.549 to 0.120. The norm of their difference fell only from 0.069 to 0.057. At update 32, O's own raw gradient norm ratio was 1.0004×. The E32 switch replaces both O dX operands. A [separate dense model experiment](../../masked_dense/directions/gradients/output/README.md) isolated the incoming dY operand in that model.

## What happened to the update?

In the late window, 99.96% of the squared Muon master-update difference came from direction after accounting for each logical matrix's change in magnitude. For AdamW the corresponding share was 97.87%. On Muon's first step the entire hidden update was 1.217× the reference length, and direction still accounted for 93.12% of the squared difference. The first-step routed dW intervention reduced the excessive magnitude, yet using it alone for 64 steps raised final loss on all three Muon seeds.

### Does solver rounding explain the amplification?

The table tracks the two different backward inputs through the same FP32 Newton–Schulz iterations. The measured column uses the actual optimizer step after removing weight decay. Values are median relative L2 discrepancies over three seeds at updates 384, 756, 1,128 and 1,500. These 12 observations use fewer steps than the [previous 33-observation table](../gradients/README.md).

| Matrix group | Nesterov | Normalized | Iteration 1 | 2 | 3 | 4 | 5 | Measured |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V heads | 12.8% | 12.6% | 12.7% | 14.9% | 20.3% | 29.1% | 35.3% | 35.6% |
| O | 11.4% | 10.9% | 10.9% | 12.2% | 16.9% | 24.6% | 34.1% | 34.3% |
| Shared SiTU | 15.5% | 17.4% | 17.6% | 19.7% | 25.9% | 34.5% | 43.7% | 43.7% |
| Routed gate and up | 11.8% | 14.4% | 13.9% | 15.8% | 22.2% | 31.6% | 37.5% | 37.7% |
| Routed down | 14.4% | 15.6% | 16.6% | 19.8% | 26.2% | 34.2% | 40.0% | 40.1% |

The last three iterations account for most of the late increase. The input to this diagnostic is the same BF16 Nesterov tensor as in the trainer. Moving subsequent arithmetic to FP32 preserves almost all the gap. That does not make the two solvers interchangeable. For fixed input, the median relative difference between the actual and FP32 operators ranges from 1.8% to 3.5% late and reaches 23.1% on the first step for the MXFP8 routed gate and up group. These numbers measure solver sensitivity. They say nothing about whether fewer iterations would learn better.

### Which directions change?

For a normalized reference Nesterov matrix, take the leading singular directions needed to cover 99% of its squared norm. Project the initial and final differences onto the remaining directions on the smaller matrix axis. These directions start with little energy, but are numerous. The table reports median percentages for the same 12 observations.

| Matrix | Fraction of directions outside 99% | Initial share of squared disagreement | Final share of reference update energy | Final share of squared disagreement |
|---|---:|---:|---:|---:|
| V | 64.9% | 56.2% | 64.8% | 93.7% |
| O | 78.6% | 66.5% | 74.9% | 96.6% |
| Shared SiTU | 65.0% | 45.8% | 62.2% | 90.1% |
| Routed gate and up | 62.9% | 53.1% | 61.6% | 93.2% |
| Routed down | 63.6% | 17.3% | 61.8% | 89.0% |

For routed down, the directions outside the leading set carry just 0.94% of reference energy after normalization. After the solve they carry 61.8% of reference energy and 89.0% of disagreement. This is consistent with Muon bringing low-energy directions up toward comparable singular values. For small singular value s, one polynomial step starts with 3.4445 s and the next term is cubic. The evidence localizes the amplification to these directions. It cannot identify which of them are useful for learning.

## Can we change the scale rounding in one pass?

The final experiment used six additional training runs and twelve fresh controls. The candidate rounds E4M3 gradient scales to nearest with ties down across both gradient directions in the routed and shared experts, QKV and O. It retains NVFP4 matrix products, MS-EDEN and the original random signs. All controls reproduced every original training record, five checkpoint scores and both final readouts.

| Optimizer | Standard → nearest loss | Seeds improved | Standard → nearest ms per full step | Paired speed vs standard | Faster groups | Standard → nearest vs MXFP8 |
|---|---:|---:|---:|---:|---:|---:|
| AdamW | 0.47795 → 0.48115 | 1/3 | 8.728 → 8.739 | 1.0006× | 7/12 | 1.1553× → 1.1548× |
| Muon + AdamW | 0.44403 → 0.44290 | 2/3 | 10.435 → 10.404 | 1.0041× | 8/12 | 1.1267× → 1.1291× |

Times are medians of the twelve group medians. The speed ratios use paired samples, which explains the small sign reversal on AdamW. Setup peak incremental allocations for MXFP8, standard NVFP4 and nearest were 2,082, 1,742 and 1,743 MiB with AdamW and 1,840, 1,502 and 1,500 MiB with Muon. These figures include cold setup in a process holding multiple graphs.

**Keep stochastic rounding.** Nearest increased AdamW loss on the smaller validation window in all three seeds. The Muon improvement was small relative to the paired sample deviation of 0.00143. This comparison changes more sites than the [earlier dense SiTU-only study](../../masked_dense/rounding_width/README.md). It provides no basis for changing the optimizer, the training defaults or the 1.30× whole-update goal.

The [projection follow-up](../projections/README.md) tests QKV and O separately, including their input and weight gradients, and measures the cost of the whole-projection switches in single-pass training.
