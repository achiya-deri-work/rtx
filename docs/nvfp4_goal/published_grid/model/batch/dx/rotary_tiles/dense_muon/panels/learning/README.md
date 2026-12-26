# E128 training at 32K with registered SiTU panels

[Frozen protocol](protocol.md) · [Per-seed changes](late_pairs.csv) · [All validation readings](points.csv) · [Cohort statistics](summary.csv) · [Stable crossings](crossings.csv) · [100-step timings](sustained.csv) · [Setup and memory](performance.csv)

**NVFP4 reached the MXFP8 endpoint in less GPU time in all six pairs.** At equal tokens the mean native loss was higher in both cohorts. AdamW met its frozen endpoint margins. Muon missed both. Use MXFP8 as the fixed-token reference for Muon.

## Held-out results

Each cell averages the per-seed means over five late validation points. The data comparison covers steps 2,600–3,000. The time comparison uses five matched GPU budgets per pair. The worst time mismatch was 0.021%. Accuracy differences are percentage points, NVFP4 minus MXFP8.

| Optimizer | Matched by | Native loss MX → NV | Native accuracy MX → NV | Common BF16 Δ loss | Common BF16 Δ accuracy |
|---|---|---:|---:|---:|---:|
| Muon | Tokens | 0.57671 → 0.58497 | 81.560% → 81.321% | +0.00558 | −0.159 |
| Muon | GPU time | 0.57671 → 0.56362 | 81.560% → 81.969% | −0.01570 | +0.487 |
| AdamW | Tokens | 0.62047 → 0.62557 | 80.267% → 80.117% | +0.00319 | −0.089 |
| AdamW | GPU time | 0.62047 → 0.59796 | 80.267% → 80.930% | −0.02444 | +0.722 |

At matched time NVFP4 had lower loss and higher accuracy on all 30 late comparisons in each evaluation mode. On equal data the common BF16 readout reduces the mean loss gap by 0.00268 with Muon and 0.00191 with AdamW. Most of the gap survives changing the evaluation precision. Switching inference precision alone is unlikely to close it.

The prespecified check uses **only the native 3,000-step endpoint**. The sample standard deviations of the three controls were frozen before starting NVFP4. Upper loss and lower accuracy bounds use a one-sided paired 95% t calculation. Both limits must pass.

| Optimizer | Δ loss | Upper bound / limit | Δ accuracy | Lower bound / limit | Result |
|---|---:|---:|---:|---:|---|
| Muon | +0.00855 | +0.01040 / +0.00966 | −0.284 | −0.338 / −0.294 | Miss |
| AdamW | +0.00459 | +0.00701 / +0.01708 | −0.115 | −0.211 / −0.480 | Within limits |

## Training efficiency

| Optimizer | Targets/s MX → NV | Paired speed range | 100-update windows ≥1.30× | Mean peak MiB MX → NV | NV steps at final time |
|---|---:|---:|---:|---:|---:|
| Muon | 841,690 → 1,087,153 | 1.288–1.296× | 2/87 | 4,478 → 4,100 | 3,839–3,859 |
| AdamW | 893,869 → 1,181,253 | 1.321–1.322× | 86/87 | 5,166 → 4,793 | 3,930–3,931 |

Each paired speed divides the elapsed times from steps 101 through 3,000. The peak includes the validation model and resident input data. For native validation, the first recorded NVFP4 point matching both MXFP8 endpoint metrics and holding thereafter saved 10.32–13.79% of measured time with Muon and 13.80–13.82% with AdamW. There were four or five qualifying observations per pair. These are discrete checks. After step 3,000 only the five time-matched readouts were taken.

## Replaying the earlier NVFP4 history

All six pairs passed the input, initialization, validation and timing checks. Both seed 711 Muon runs agree with their corresponding registered benchmarks through 524 updates. Five of six NVFP4 runs matched the [earlier BF16-router study](../../../learning/README.md) exactly through 3,000 updates. Muon seed 713 first differed at update 526. Final validation loss was 0.00113 higher and accuracy 0.050 points lower than that older NVFP4 run. This seed remains in every reported comparison.

The [controlled replays](drift.json) vary one schedule at a time. Grouped Muon with either shared or routed panels reverted separately reproduced the current 600-step history. Keeping both panels and restoring independent dense Muon solves reproduced the older history. The unchanged grouped plan repeated the current run. To repeat on GPU 1, use the training environment and run `python -m benchmarks.probe_situ_panel_drift OUTPUT.json gwp gpw spp gpp`. The three letters encode grouped or serial Muon, shared projection schedule and routed schedule. The last two positions use p for panels and w for the original schedule.

### Where the first difference entered

The [step-525 replay](rounding.json) captures dense gradients and the pre-update state before the grouped solver runs. Given identical inputs the first difference is one BF16 Frobenius norm in the first layer’s 768 × 512 shared down matrix. The batched norm is 0.032958984375 and the independent norm is 0.03271484375. After five Newton–Schulz iterations, 30,434 BF16 parameters and 360,952 FP32 master entries differed. Momentum matched. The other 15 matrices had identical updates. The discrepancy appears in training metrics on the next step.

The corrected grouped solver reduces norms using the original per-layer extents and batches the independent matrix products. In particular QKV retains 36 matrices per norm launch and the shared gate/up retains two. The training script for this frozen study explicitly replays the older batched norms. Run `python -m benchmarks.probe_situ_muon_rounding OUTPUT.json` for the diagnostic and `python -m benchmarks.check_situ_muon_norm OUTPUT.json` for the corrected replay. Use the same GPU and environment as the Muon study.

The [corrected seed 713 replay](independent713.json) matched all 3,000 training triplets and all 30 native and common BF16 validation points from the independent solver. The step-3,000 validation loss returned to 0.572406. The 12-run tables above remain frozen. This replay tests the numerical fix and does not replace a pair or establish new quality margins. With the original files in place, `python -m benchmarks.report_situ_panels --check-replay` verifies the full study and this extra replay together.

## What the comparison measures

Both precisions trained the [same four-block decoder](../../../../learning/README.md) with 165,584,904 parameters and 19,308,552 active per token. Each update uses 64 sequences of 512 next-byte targets. The 128 experts receive exactly 1,024 assignments apiece. QKV, O, shared and routed SiTU use each arm's format for forward **and** backward. The attention core uses deterministic BF16 SDPA. Both models use RMS prenorm, QK normalization, FP32 rotary tables, a BF16 router input projection with FP32 output and the same balancing rules. The [32K schedule](../update1registered.json) was fixed before training.

Muon uses five iterations with per-head QKV matrices and AdamW on the remaining parameters. The other cohort uses AdamW throughout. They ran on different HOME RTX 5090s. Compare precisions within an optimizer. All three MXFP8 controls preceded the NVFP4 runs on each card. Use the [interleaved benchmark](../README.md) for speed qualification and this sequential comparison for observed training budgets.

The fixed-data endpoint is 98,304,000 targets per run. The time comparison permits additional NVFP4 updates. Timing starts after 100 updates and includes gradient clipping, parameter updates and preparation of the next weights. It excludes compilation, evaluation and logging. Native validation uses each arm's own kernels. The common BF16 evaluation copies the learned parameters into the same model and recomputes dispatch with FP32 routing. A change in the gap between readouts includes routing changes and cannot identify a single source of quantization error.

## Reproduction and interpretation

Run both commands in the [protocol](protocol.md) and then `python -m benchmarks.report_situ_panels` from the repository root with the original TinyStories token file. The report rechecks ordered input hashes, validation split, initialization, GPU identity, training histories, budget alignment, registration reference and frozen margins. [Sensitivity](sensitivity.csv) drops one late reference step at a time. The five late measurements per seed are correlated. Only three initializations and data orders contribute independent pairs. The margins use those same three control seeds and are specific to this study.
