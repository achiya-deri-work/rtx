# QKV versus output projection in E36

[Interactive curves](index.html) · [Protocol](protocol.md) · [Paired summary](summary.csv) · [All 24 runs](seeds.csv) · [Per-seed effects](effects.csv) · [Averages and standard deviations](means.csv) · [Checkpoints](trajectory.csv) · [Reproduction](reproduce.md)

**QKV and O both contribute to the Muon loss gap.** The [gradient probe](../e36_cross/README.md#where-the-gradient-norm-accumulates) gave O more than twice the squared gradient norm of QKV combined in the late Muon window. O did not show a consistently larger training penalty. The comparison changes both directions of each projection, including saved operands and stochastic rounding. It does not isolate forward error.

## Learning at matched tokens

Twelve new runs independently change QKV or O in all six layers. Six [MXFP8 controls](../e36/README.md) and six [joint projection runs](../e36_cross/README.md) complete the design. Each optimizer uses seeds 711–713, the original schedules, 600 updates at 7,680 local tokens, and 122,880 disjoint held-out targets per evaluation. Each seed starts with the same weights and sees the same ordered 4,608,000 training targets. The E36 model has 89M parameters, six D768 layers, H128 routed experts, top six, one shared H768 expert, RMS prenorm and QK normalization. Attention stays BF16 and both SiTU paths stay MXFP8. Global routing across the batch limits the use of these results for autoregressive decoding.

| Optimizer | NVFP4 | Loss | Δ loss | Accuracy | Δ pp | Common BF16 Δ loss | k tokens/s | Peak GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Muon | None | 0.85625 | — | 73.481% | — | — | 258.8 | 3.51 |
| Muon | QKV | 0.86249 | +0.00624 | 73.256% | −0.225 | +0.00656 | 261.8 | 3.45 |
| Muon | O | 0.86144 | +0.00519 | 73.262% | −0.219 | +0.00431 | 260.0 | 3.47 |
| Muon | Both | 0.86564 | +0.00939 | 73.176% | −0.305 | +0.00772 | 262.6 | 3.39 |
| AdamW | None | 0.96092 | — | 70.314% | — | — | 366.3 | 3.84 |
| AdamW | QKV | 0.96055 | −0.00037 | 70.377% | +0.063 | −0.00104 | 372.2 | 3.78 |
| AdamW | O | 0.95897 | −0.00195 | 70.414% | +0.100 | −0.00251 | 368.1 | 3.80 |
| AdamW | Both | 0.96020 | −0.00073 | 70.349% | +0.035 | −0.00199 | 373.5 | 3.73 |

The rates and mean peak allocations cover steps 101–600 in separate runs. Muon uses GPU 0 and includes AdamW for the remaining parameters. AdamW uses GPU 1. Common BF16 evaluates all arms with the same forward precision. All runs finished with finite measurements. None of the six comparisons cleared both one-sided 95% bounds relative to one sample SD of the three MXFP8 endpoints.

| Muon native loss change | 711 | 712 | 713 | Mean at 600 | Mean at 400, 500, 600 |
|---|---:|---:|---:|---:|---:|
| QKV | +0.00624 | +0.00557 | +0.00691 | +0.00624 | +0.00606 |
| O | +0.00356 | +0.00774 | +0.00427 | +0.00519 | +0.00634 |
| Both | +0.00763 | +0.00969 | +0.01086 | +0.00939 | +0.01197 |

The paired O minus QKV difference is −0.00105 with sample SD 0.00279. Its sign reverses on seed 712 and for the average of the last three checkpoints. Averaging the effects across both orders of switching precision gives QKV +0.00522 and O +0.00417 at step 600. The same calculation on the late mean gives +0.00585 and +0.00613. Three seeds support treating both as candidates for accuracy work. AdamW endpoint means are favorable but the ranking also changes in the late window. These short runs cannot establish long-horizon equivalence.

## Full-step timing and numerical equivalence

[Step distributions and phase times](step.csv) · [GPU 0 Muon](muon_step.json) · [GPU 1 AdamW](adamw_step.json)

This separate test measures the [selected QKV and O plans](../e36_cross/README.md#projection-speed-on-the-actual-e36-shape) together. The table names every change from full MXFP8. Here NVFP4 SiTU includes the fixed outer multiplier for routed weights. All four arms include the router, shared expert, clipping, FP32 master gradients, optimizer, BF16 copy and the rest of the model. Each optimizer used its own card, seed 711, deterministic compiled training and the same ordered data per arm.

| Optimizer | NVFP4 layers | Median step ms | p95 ms | p99 ms | k tokens/s | Selected vs row |
|---|---|---:|---:|---:|---:|---:|
| Muon | None | 31.157 | 31.302 | 31.315 | 246.5 | 1.0759× |
| Muon | SiTU only | 29.505 | 29.656 | 29.677 | 260.3 | 1.0193× |
| Muon | SiTU + original projections | 29.137 | 29.289 | 29.331 | 263.6 | 1.0059× |
| Muon | SiTU + selected projections | 28.980 | 29.155 | 29.185 | 265.0 | 1.0000× |
| AdamW | None | 22.399 | 22.471 | 22.508 | 342.9 | 1.1022× |
| AdamW | SiTU only | 20.681 | 20.818 | 20.823 | 371.4 | 1.0171× |
| AdamW | SiTU + original projections | 20.369 | 20.537 | 20.556 | 377.1 | 1.0022× |
| AdamW | SiTU + selected projections | 20.339 | 20.560 | 20.735 | 377.6 | 1.0000× |

Each arm has 16 interleaved measurements of eight training updates each. Ratios use matched group medians. The selected plans gained 0.32–0.66% in all four Muon groups versus original NVFP4. AdamW ranged from −0.24% to +0.41% and won three groups. Treat the AdamW schedule change as a tie. Switching projections from MXFP8 while holding NVFP4 SiTU fixed gained 1.93% and 1.71% respectively.

At steps 1, 8, 40, 72, 104, 136 and 148, the original and selected NVFP4 runs had exactly equal model weights, FP32 masters, master gradients, optimizer tensors and CUDA RNG state. Loss and gradient norm matched at all timed sample endpoints. Deterministic mode and additional controls make the absolute rates different from the ordinary learning runs. No validation, checkpoint or compile time enters these step measurements.

The twelve subsequent phase traces per arm use CUDA events. Across the six layers, the selected schedules cut median backward time from 10.435 to 10.327 ms for Muon and 10.140 to 10.036 ms for AdamW. Forward was slightly slower in both traces. The optimizer alone took 9.97 and 1.64 ms respectively. The layer speedups translate into small gains at the model boundary.

## First-hit deployment

Two cold searches per card used eight trials per shape with a 90-second soft cap. Each search used the same explicit fixed numerical policy. A second process loaded the two entries in the opposite order, compiled the selected layers and timed them against MXFP8 plan 1. The [original matched screen](../e36_cross/README.md#projection-speed-on-the-actual-e36-shape) used equal search effort for both formats. The present experiment tests selection and cache behavior against that fixed control.

Both [prior](stune0.json) [searches](stune1.json) found the O schedule. QKV selected the 128×128 dW tile with separate peaks. The eight trials included fused peaks only on smaller tiles. The [prior GPU 0](stune0_reload.json) and [prior GPU 1](stune1_reload.json) deployments already passed both thresholds. The revised [experimental adapter](../../../rtx/autotune/eden_projection.py) pairs the full tile with fused peaks when splitting its grid to 64×128 requires a second wave while the full grid fits within one. At E36 that is 108 versus 216 blocks on 170 SMs. The set of legal schedules, trial count, cache identity and numerical defaults are unchanged. An existing compatible entry continues to load.

An isolated compiled comparison changed only peak handling. QKV backward gained 0.78% on [GPU 0](pairq0.json) and 1.56% on [GPU 1](pairq1.json). Combined time improved by 0.80% and 1.12%, respectively. Both backward and combined speed improved in all eight groups, with opposite capture order on GPU 1. Outputs, gradients and CUDA RNG matched on the test draw. Forward varied slightly.

| GPU | Layer | Cold search s | Best and selected µs | Fresh lookup ms | Compiled F / B vs MX | Worst F / B |
|---|---|---:|---:|---:|---|---|
| [0](sfinal0.json) | [QKV](sfinal0_reload.json) | 9.45 | 158.56 | 1.62 | 1.500 / 1.270 | 1.492 / 1.268 |
| 0 | O | 6.51 | 71.73 | 2.87 | 1.575 / 1.352 | 1.559 / 1.349 |
| [1](sfinal1.json) | [QKV](sfinal1_reload.json) | 8.43 | 150.76 | 2.97 | 1.488 / 1.264 | 1.479 / 1.263 |
| 1 | O | 7.61 | 68.96 | 1.64 | 1.567 / 1.358 | 1.547 / 1.355 |

All 32 revised trials completed successfully. All four selections matched the full-step plans above and reloaded with zero evaluations. Cold time measures the call with a new tuning store and may benefit from existing compiler caches. The selected time is the median joint eager graph score. Fresh lookup excludes compilation and the first invocation of the selected plan. Each layer ratio uses four interleaved groups with 16 observations of 12 paired replays per arm.
