# MXFP8 MLP tuning by kernel role

December 23, 2026. This study compares cold training searches for SwiGLU with recomputation, saved MXFP8 products, and two narrow shared-expert shapes. The role-balanced policy runs in the benchmark acquisition arm. The ordinary first-hit selection policy and cache format are unchanged.

## Why the first search missed most of the space

The completed earlier cohort had 30 guided standalone MLP sessions. All 77 targeted probes were single changes to the derivative GEMM register counts. One beat its parent by at least 1.5% during tuning. The implementation looked for individual tile and stage names while the adapter exposes compound coordinates such as `gemm_geometry`, `gemm_stages` and `gemm_maxrregcount`. The paired ping-pong schedule also requires a complete legal configuration. The earlier export planner counted zero new jobs for all 77 probes because it omitted the derivative.

## Changes

* The [compile planner](../rtx/autotune/_compile_jobs.py) now emits jobs for derivative quantization of X and W, and for the prequantized GLU derivative itself. Its signature distinguishes joint, separate, saved, native-scale, fused dX, fused dW and both-orientation outputs. The derivative takes E8M0 scales, and prepared forward uses the byte ABI. On-chip derivative compilation still runs in the evaluator. Job counts describe the exportable factories. They do not cover all graph and framework setup.
* The [proposal generator](../benchmarks/dense_portfolio.py) switches whole ping-pong schedules, including raster and swizzle choices, and borrows compatible conventional GEMMs from measured parents. Gate/up and down each get a forward, dX and dW opportunity. Weight-gradient candidates change the split count with the reduction geometry, workspace and epilogue. Stream overlap, pipeline depth, tile geometry, packing, quantization launches and register budgets have separate opportunities. Moving gate dX to row-major for fused gradient packing rebuilds the matching ping-pong schedule.
* The opening and evaluation contract stay intact. The scheduler gives priority to unvisited roles after the opening. It skips exhausted roles, checks legality and deduplicates active configurations, then scores up to six legal options per role. A user time limit can still end search before coverage. After the first rotation the ordinary scheduler assigns subsequent trials. Every guided proposal retains its measured parent and role.

## Design

The panel uses training-split architectures from the previous cohort. It leaves the 12 reserved architectures untouched. Both arms use the corrected planner, identical weights, inputs, activation state, seed, outer graph capture, seven opening IDs, and fresh process and object caches. The 24-trial comparison disables early admission in both arms and keeps a common 120-second ceiling. It measures selected kernel quality at a fixed trial count. Cold search cost is reported separately.

A third process replays promoted configurations with ABBABAAB, BAABABBA, BAABABBA and ABBABAAB, separated by four seconds. Each ratio divides the current arm's median by the guided arm's median in the same block. A win requires a median ratio of at least 1.015 and agreement in all four blocks. Losses use the reciprocal threshold. Identical selections count as 1.0. A failed timing gate invalidates the comparison. The workload is one forward and backward MLP component with synthetic BF16 inputs. These measurements do not establish whole-model speedups or held-out generalization.

The first snapshot grouped loop unrolling with geometry, scale recycling with stages, and packing with launch configuration. The four-pair follow-up separates packing and requires a genuine change to tile geometry and stage count. It repeats four workloads. Analyze the panels separately.

## First panel

The 11-role snapshot won 11 of 12 comparisons. The remaining comparison was inconclusive. Median replay speedup was **1.054×**. All 576 trials were eligible and all 103 requested derivative jobs built. The ten standalone comparisons had nine wins. Both narrow shared-expert schedules won.

The median speedup is unweighted. Latencies below are medians of the four block medians for each arm, so their ratio can differ slightly from the reported median of block ratios. Positive extra seconds mean a longer cold search.

| Board | Model | State | Tokens × input × hidden | Current ms | Guided ms | Speedup | Decision | Extra search s |
|---|---:|---|---|---:|---:|---:|---|---:|
| 5090-0 | 0 | Recompute | 6144 × 768 × 2304 | 0.8658 | 0.8421 | 1.028× | Guided | +2.15 |
| 5090-0 | 2 | MXFP8 saved | 6144 × 512 × 1792 | 0.4309 | 0.4077 | 1.056× | Guided | +4.12 |
| 5090-0 | 32 | Recompute | 3072 × 512 × 1536 | 0.2491 | 0.2279 | 1.093× | Guided | +6.45 |
| 5090-0 | 1 | Shared | 6144 × 512 × 128 | 0.0793 | 0.0779 | 1.017× | Guided | -4.66 |
| 5090-1 | 18 | MXFP8 saved | 4608 × 1536 × 3200 | 1.3308 | 1.2645 | 1.053× | Guided | +2.07 |
| 5090-1 | 16 | Recompute | 7680 × 512 × 1024 | 0.3383 | 0.3298 | 1.026× | Guided | +3.83 |
| 5090-1 | 40 | Recompute | 1536 × 512 × 1536 | 0.1487 | 0.1275 | 1.166× | Guided | +2.44 |
| 5090-1 | 17 | Shared | 9216 × 1024 × 128 | 0.1580 | 0.1448 | 1.092× | Guided | +2.45 |
| 5060-laptop | 32 | Recompute | 3072 × 512 × 1536 | 1.6796 | 1.6457 | 1.027× | Inconclusive | +4.60 |
| 5060-laptop | 34 | MXFP8 saved | 1536 × 1024 × 2176 | 2.2592 | 2.1385 | 1.055× | Guided | +3.67 |
| 5070-laptop | 46 | MXFP8 saved | 4608 × 512 × 1152 | 1.0659 | 1.0214 | 1.048× | Guided | +6.13 |
| 5070-laptop | 40 | Recompute | 1536 × 512 × 1536 | 0.6287 | 0.5875 | 1.070× | Guided | +5.58 |

[First-panel trial summaries, program hashes, configuration differences and replay samples](dense_portfolio_first.json).

The guided searches consumed 593.39 seconds in total versus 554.55 seconds for current, averaging 3.24 extra seconds per shape. Measured export waits accounted for about 18 of the 38.84 extra seconds. The scoring loop accounted for 3.40 seconds across all guided runs. Across the 11 wins, median estimated payback was about 126,000 calls per cached shape. This estimate divides the positive difference in cold setup time by the median block latency saved per training call. It assumes stable reuse. It counts zero extra calls when guided setup was faster. It does not model training frequency, validation, or per-layer cache reuse.

Among 110 targeted moves on ordinary and saved standalone MLPs, 13 cleared the 1.5% parent threshold during search. Eight were dW changes. The largest paired gain, on model 40 on 5090-1, combined two-way instead of four-way dW splits on both projections, backward overlap, a down raster change and recomputation unrolling. Its four block ratios ranged from 1.164 to 1.167. A single coordinate cannot explain this comparison.

## Follow-up with twelve roles

On both saved-product workloads the recompute tile width changed from 64 to 128 and the pipeline changed from two stages to one with a different scale owner. Both ordinary workloads changed the warp layout within a 128 × 64 tile and tested three stages instead of two. In the packing slot the ordinary workloads tested fused gate gradient quantization, while the saved workloads changed the reblocking warp count. The field-level changes are in the [follow-up report](dense_portfolio_followup.json).

| Board | Model | State | Tokens × input × hidden | Current ms | Guided ms | Speedup | Decision | Extra search s |
|---|---:|---|---|---:|---:|---:|---|---:|
| 5090-0 | 2 | MXFP8 saved | 6144 × 512 × 1792 | 0.4307 | 0.4152 | 1.036× | Guided | +2.95 |
| 5090-1 | 16 | Recompute | 7680 × 512 × 1024 | 0.3380 | 0.3377 | 1.001× | Inconclusive | +2.25 |
| 5060-laptop | 32 | Recompute | 3072 × 512 × 1536 | 1.6347 | 1.5830 | 1.010× | Inconclusive | +5.36 |
| 5070-laptop | 46 | MXFP8 saved | 4608 × 512 × 1152 | 1.0723 | 1.0354 | 1.036× | Guided | +5.97 |

The final policy won both saved-product cases. The two recompute comparisons were inconclusive. All 192 trials were eligible, with 34 derivative jobs built. The median was **1.023×** compared with 1.038× for these same four board/workload combinations in the first panel. Each version ran one cold search per arm. Different trial sequences and timing noise limit attribution of this difference. All 272 adaptive decisions across both panels correctly predicted how many distinct export jobs were new.

Keep the broad policy opt-in for data collection. The next production candidate is a shorter opening with independent two-way dW splits and an overlap alternative on recompute workloads. Validate that opening against the current policy at an equal cold wall-clock budget on the reservation split before promotion.

## Reproduction

Use the [cost and rank training procedure](search_acquisition.md) with the current export planner, and put the four model files and rules in a fresh directory. Use the prior 60-model manifest as the source. Each board needs one idle GPU selected by UUID, a private CUDA cache and the same source, models and plan. The optional `--followup` selects the four-pair subset. Running the full panel with today's checkout also uses the final twelve roles.

```bash
python -m benchmarks.acquisition_cohort prepare "$out" --dense-from "$previous/plan.json" --followup
python -m benchmarks.acquisition_cohort queue "$out" "$board"
python -m benchmarks.acquisition_index "$out"
python -m benchmarks.dense_report "$out"
```

The archive retains per-trial configurations, decisions, error checks and export traces. The [report verifier](../benchmarks/dense_report.py) checks experiment identity, opening IDs, promotion IDs, sample order and ratios. A role's screening count compares a proposal to its parent once. Attribution of a final replay gain to one field requires separate ablation.
