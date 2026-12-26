# Where the 3,000-step NVFP4 gap comes from

[Interactive curves](index.html) · [CUDA Graph and dispatch analysis](dispatch.md) · [Protocol](protocol.md) · [Reproduction](reproduce.md) · [Endpoints](summary.csv) · [Paired seeds](seeds.csv) · [Effects](effects.csv) · [Trajectories](trajectory.csv)

**Both projections and SiTU contribute.** On the 32M dense model their validation loss contributions are similar under both optimizers. MoE with AdamW is the exception. Its projection-only mean is essentially flat, and combining both changes performs better than SiTU-only. The 82M MoE with Muon again shows a penalty for both layer families.

The comparison adds 24 crossed runs to the [24 original runs](../duration/README.md). All 48 runs completed 3,000 optimizer steps with finite metrics. This totals 144,000 updates, of which 72,000 are new. Each run saw the same 24,576,000 ordered byte targets and 131,072 held-out targets per evaluation. Each optimizer and model combination uses the same initial weights per seed across the four cells. All arms use BF16 attention with QK norm, RMS prenorm, no sink and the same optimizer policy. Muon includes AdamW on the remaining parameters.

## Validation at equal tokens

Each entry averages three seeds. The two individual changes switch only the named sublayers from MXFP8 to NVFP4 for forward and backward. Projections include QKV and O together. Sparse SiTU includes both the routed bank and shared expert. The interaction is the combined loss gap minus the two individual gaps. A negative interaction means the combined gap is smaller than the sum.

| Model and optimizer | MXFP8 loss | Projection gap | SiTU gap | Both gap | Interaction ± sample SD | Both accuracy change, pp |
|---|---:|---:|---:|---:|---:|---:|
| Dense AdamW | 0.75427 | +0.00616 | +0.00634 | +0.01322 | +0.00073 ± 0.01009 | −0.368 |
| Dense Muon | 0.68545 | +0.00577 | +0.00500 | +0.01085 | +0.00008 ± 0.00074 | −0.342 |
| MoE AdamW | 0.73813 | −0.00024 | +0.00477 | +0.00142 | −0.00310 ± 0.00052 | −0.047 |
| MoE Muon | 0.66830 | +0.00312 | +0.00396 | +0.00647 | −0.00062 ± 0.00276 | −0.117 |

**Time changes the diagnosis.** Average each factor's marginal effect across the two possible orders of switching precision. The two resulting values sum to the combined gap for every seed. The pairs below give projection / SiTU contributions, in loss units. Each late value averages steps 2,600 through 3,000 within seed.

| Model and optimizer | Step 600 | Step 3,000 | Late average |
|---|---:|---:|---:|
| Dense AdamW | +0.00539 / +0.00305 | +0.00652 / +0.00670 | +0.00690 / +0.00638 |
| Dense Muon | +0.01420 / +0.00957 | +0.00581 / +0.00504 | +0.00585 / +0.00511 |
| MoE AdamW | +0.00149 / +0.00138 | −0.00179 / +0.00322 | −0.00171 / +0.00438 |
| MoE Muon | +0.00839 / +0.00804 | +0.00281 / +0.00365 | +0.00331 / +0.00298 |

Both Muon contributions shrink substantially. The dense AdamW interaction is much less stable across seeds than its mean suggests. MoE AdamW projection-only differences are +0.00308, +0.00127 and −0.00508. The average here cannot establish equivalence.

### How much remains on common BF16 readout?

All three gaps in this table use a common BF16 evaluation of the trained weights. The MoE recomputes routes for that evaluation. Native final accuracies for each individual intervention are included alongside. The difference between native and BF16 measurements is descriptive. The common readout changes the evaluated activations too.

| Model and optimizer | Projection loss gap | SiTU loss gap | Both loss gap | Projection accuracy % | SiTU accuracy % |
|---|---:|---:|---:|---:|---:|
| Dense AdamW | +0.00503 | +0.00505 | +0.01101 | 76.456 | 76.461 |
| Dense Muon | +0.00392 | +0.00276 | +0.00694 | 78.380 | 78.395 |
| MoE AdamW | −0.00112 | +0.00414 | −0.00014 | 77.038 | 76.919 |
| MoE Muon | +0.00195 | +0.00248 | +0.00386 | 78.914 | 78.907 |

**None of the twelve changes cleared both original empirical limits.** For projection-only, one-sided 95% upper loss limits were 0.02030, 0.00835, 0.00698 and 0.00857 respectively. Corresponding margins frozen from the three MXFP8 controls were 0.00667, 0.00211, 0.00268 and 0.00103. Three seeds leave substantial uncertainty. The [summary](summary.csv) includes lower accuracy limits and all comparisons.

### Range and gradients

On the final held-out pass for MoE AdamW, 16,773 of 3,623,878,656 O inputs across the six runs with NVFP4 projections exceeded magnitude 14 (4.63 per million). The maximum was 17.375. No other NVFP4 projection input exceeded 14 and none exceeded 21. The fixed outer factor restricts the /4 candidate above 14, but the /6 candidate still has headroom. The probes count input magnitudes, not actual scale choices. No training-time range conclusion follows.

Maximum reported gradient norm across the 48 runs was 29.09. Dense Muon clipped 34–36% of steps and sparse Muon about 24–26%. AdamW clipped about 4% and 2% respectively. Each precision switch changes stochastic draw consumption and potentially which experts are chosen. The experiments measure the whole layer precision policy, including its saved operands and gradient rules.

## Training cost

Steady thousands of targets/s and mean per-run peak allocation in GiB, steps 101–3,000. The optimizer is included. The original controls ran before the crossed arms on the same card within each row. This is the original study schedule with ordinary fullgraph compilation and direct dispatch.

| Model and optimizer | MXFP8 | NV projections | NV SiTU | Both NV |
|---|---:|---:|---:|---:|
| Dense AdamW | 805 / 2.218 | 702 / 2.094 | 919 / 2.180 | 836 / 2.084 |
| Dense Muon | 494 / 2.089 | 502 / 1.970 | 536 / 2.047 | 552 / 1.956 |
| MoE AdamW | 393 / 3.690 | 400 / 3.569 | 421 / 3.342 | 428 / 3.246 |
| MoE Muon | 292 / 3.384 | 296 / 3.266 | 306 / 3.037 | 310 / 2.943 |

Using the same elapsed training time across all four policies within seed, the late average joint loss gaps are +0.00377, +0.00006, −0.01044 and −0.00010 respectively. The dense AdamW horizon is shorter here than in the original two-policy study because projection-only is slower. These estimates interpolate validation checkpoints. The arms see different token counts and adjacent checkpoints can fluctuate substantially. Timings from separate learning runs do not qualify individual forward or backward targets.

[GPU samples](gpu.csv) start after initial setup and continue until both training workers exit. GPU 0 begins its next profiling task after its own training ends. The two cards have different cooling and sustained clocks.
