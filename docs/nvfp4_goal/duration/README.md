# Does the NVFP4 training gap persist at 3,000 steps?

[Interactive validation curves](index.html) · [Protocol](protocol.md) · [Cohorts](summary.csv) · [Seeds](pairs.csv) · [Trajectories](trajectory.csv) · [GPU samples](gpu.csv)

**The gap shrank under Muon in both models and persisted at matched tokens.** NVFP4 trailed MXFP8 in final native loss in 10 of 12 matched seed pairs. MoE with AdamW was the closest comparison. All 24 runs completed with finite metrics. None of the four cohorts met both predeclared quality limits.

This extends the [five-model screen](../matrix/README.md) with 72,000 new optimizer updates. Each of the 24 runs consumed 24,576,000 training targets from the same ordered TinyStories byte stream. The aggregate 589,824,000 targets include repeated data across arms and seeds. Each validation used 131,072 held-out targets. Both models have six D768 blocks, causal attention, RMSNorm, QK norm, no sink and about 32M active parameters. MoE uses 32 H128 experts, top four, and a shared H768 path. Pool-wide balancing couples token positions, so this study only evaluates the training recipe.

## Fixed data

Mean native validation loss and accuracy across seeds 711–713. Each arrow goes from MXFP8 to NVFP4. All differences use NVFP4 minus MXFP8. Muon includes AdamW for the remaining parameters. The 600-step point comes from the same trajectories.

| Model and optimizer | Loss at 3,000 | Accuracy % at 3,000 | Loss gap at 600 | Loss gap at 3,000 | Mean gap 2,600–3,000 | BF16 readout gap at 3,000 |
|---|---:|---:|---:|---:|---:|---:|
| Dense AdamW | 0.75427 → 0.76750 | 76.627 → 76.259 | +0.00844 | +0.01322 | +0.01328 | +0.01101 |
| Dense Muon | 0.68545 → 0.69630 | 78.575 → 78.233 | +0.02377 | +0.01085 | +0.01097 | +0.00694 |
| MoE AdamW | 0.73813 → 0.73955 | 77.062 → 77.015 | +0.00287 | +0.00142 | +0.00267 | −0.00014 |
| MoE Muon | 0.66830 → 0.67477 | 78.952 → 78.835 | +0.01643 | +0.00647 | +0.00628 | +0.00386 |

The common BF16 readout rescored the learned weights. It reduced the measured gap in all four cohorts. The dense gaps persisted, so evaluation quantization alone cannot explain them. QKV, O and SiTU layers changed precision together. The [crossed follow-up](../factorial/README.md) separates projection and SiTU precision at the same token budget. The attention core stayed the same.

| Cohort | Upper loss limit / maximum | Lower accuracy limit / minimum, pp | NVFP4 loss wins |
|---|---:|---:|---:|
| Dense AdamW | +0.02947 / +0.00667 | −0.9298 / −0.1948 | 0/3 |
| Dense Muon | +0.01274 / +0.00211 | −0.3973 / −0.0538 | 0/3 |
| MoE AdamW | +0.00825 / +0.00268 | −0.3224 / −0.0906 | 2/3 |
| MoE Muon | +0.01124 / +0.00103 | −0.3849 / −0.0795 | 0/3 |

The one-sided 95% paired limits use three seeds. Each cohort's margins are one sample standard deviation of its three MXFP8 controls, recorded before the candidates. The margins themselves are uncertain. MoE AdamW seed differences were −0.00134, +0.00607 and −0.00046. The point estimate there is within the margin, but the upper limit exceeds it.

## Training cost and time matching

Steps 101–3,000 include the optimizer and exclude validation. The table gives mean training throughput, mean paired speed ratios and mean per-run peak allocation. The two arms ran sequentially on the same card within each cohort. These observations describe the training recipe from the matrix. The separate kernel scorecard tests faster schedules under interleaving.

| Model and optimizer | GPU | k targets/s | Speed | Peak GiB | Clipped steps % | Equal-time loss gap | Late equal-time gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense AdamW | 1 | 805 → 836 | 1.038× | 2.218 → 2.084 | 3.97 → 4.01 | +0.02019 | +0.00547 |
| Dense Muon | 0 | 494 → 552 | 1.117× | 2.089 → 1.956 | 36.30 → 34.27 | +0.01896 | +0.00006 |
| MoE AdamW | 0 | 393 → 428 | 1.088× | 3.690 → 3.246 | 2.34 → 2.40 | −0.01873 | −0.01044 |
| MoE Muon | 1 | 292 → 310 | 1.063× | 3.384 → 2.943 | 25.46 → 24.09 | −0.00909 | −0.00010 |

Equal-time estimates linearly interpolate validation results at the shorter training duration in each seed pair. NVFP4 finished first in every pair. The MXFP8 comparisons correspond to roughly steps 2,895, 2,698, 2,766 and 2,828 respectively. The final column is a sensitivity check added during analysis. It averages five such comparisons inside each seed at the shorter time to reach steps 2,600 through 3,000 in increments of 100. Muon changes from an apparent endpoint advantage or disadvantage to a near tie. MoE AdamW retained a time advantage in all three late-window comparisons by seed. The data seen at equal time differ and evaluation happens only every 100 steps.

Clipping covers the full 3,000 steps. Maximum recorded gradient norm across runs was 29.02 for MXFP8 and 27.16 for NVFP4. GPU telemetry sampled every five seconds starts partway through the first dense runs and ends with the final MoE steps. The first card started a separate microbenchmark after its own training finished.

## Reproduce

These records predate the independent projection stores. In a scratch copy, apply [the matching source patch](../projection_stores/before_stores.patch) with `git apply docs/nvfp4_goal/projection_stores/before_stores.patch` before auditing or reproducing these records. Leave the older matrix patch unapplied.

Use the experimental checkout and the token file specified by the driver. Run these commands from the repository root. The report checks the recipe and driver hashes, data, initialization, evaluation cadence and registered margins.

```bash
out=$(mktemp -d)
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=4
(
    export CUDA_VISIBLE_DEVICES=0
    python -m benchmarks.eden_duration "$out" dense32 muon &&
    python -m benchmarks.eden_duration "$out" moe82 adamw
) &
pid=$!
export CUDA_VISIBLE_DEVICES=1
python -m benchmarks.eden_duration "$out" dense32 adamw &&
python -m benchmarks.eden_duration "$out" moe82 muon
wait "$pid"
python -m benchmarks.report_eden_duration "$out"
python -m benchmarks.plot_eden_duration "$out"
```
