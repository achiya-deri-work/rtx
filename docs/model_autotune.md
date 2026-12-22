# Transformer autotuning checks

See the [tuning regression benchmark](tuning_regression.md) for the multi-device panel, rotating packs, direct confirmations and regression gate.

See [budgeted block refinement](transformer_autotuning.md) to compare compiled attention and FFN schedules together.

Use the public RTX layers to check which schedules survive a fresh process and how they perform together. From an RTX checkout with its CUDA environment active, select an idle GPU and run

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.model_autotune all autotune_logs/models-balanced
```

Use a new output directory for a cold search. The default benchmark effort is `balanced`. Each model runs in three processes. `prepare` populates or reuses the cache, `verify` checks reuse and times the repeated block, and `whole` checks the full stack. Each phase also works individually with a model name and `--phase`. The summary groups shapes by winner ID and flags expired confirmations. The JSON contains the configurations, counts, errors and timings.

## Model matrix

All five use pre-RMSNorm, MXFP8 attention with split-half RoPE, residual additions, direct token embeddings, final RMSNorm and a tied classifier. Dense layers use MXFP8MLP. Sparse layers use BalancedMoE with a 64-wide router and four routed experts per token. The packed offsets delimit attention. Routing balances across the flattened token pool.

| Model | Layers × width | Attention | Sequence lengths | FFN or experts × hidden + shared width | Rows per expert | Total / active parameters |
|---|---|---|---|---|---:|---:|
| dense512 | 8 × 512 | Bidi MHA64 | 4 × 512 | 1536 | — | 27.40M / 27.40M |
| dense1024 | 12 × 1024 | Causal GQA128, 8 Q / 2 KV | 4 × 2048 | 2816 | — | 135.56M / 135.56M |
| moe512 | 8 × 512 | Bidi MHA64 | 256, 576, 1024, 1600, 256, 384 | 32 × 128 + 256 | 512 | 62.29M / 18.25M |
| moe768 | 8 × 768 | Bidi MHA64 | 60 × 512 | 60 × 256 | 2048 | 302.63M / 38.39M |
| moe1b | 12 × 1024 | Bidi MHA128 | 25 × 1024 | 100 × 256 + 288 | 1024 | 1005.82M / 99.85M |

For moe1b, the model has 1,005,823,096 parameters. Subtracting the 96 unused gate, up and down projections per layer leaves 99,853,432 active per token. This convention counts the entire tied vocabulary once, all router parameters, all shared weights and all attention weights.

## Search efficiency on two RTX 5090s

For this pass the targets were 95% of Thorough throughput for Quick and
98% for Balanced. Each ratio uses a separate same-GPU comparison of a
compiled transformer block including backward, with the ordinary recipe
and matching precision. The comparison excludes optimizer time and tuning.

| Model | Quick vs earlier Quick | Quick / Thorough | Balanced / Thorough |
|---|---:|---:|---:|
| dense512 | 1.015× | 101.53% | 101.53% |
| dense1024 | 1.073× | 100.14% | 100.28% |
| moe768 | 1.053× | 99.61% | 99.61% |
| moe1b | 1.058× | 97.83% | 98.29% |

The [paired block measurements](model_search_5090.csv) include winner IDs,
errors and all timing groups. Each comparison used the same weights,
inputs and upstream gradients. The order was ABBABAAB, BAABABBA, BAABABBA,
ABBABAAB with four seconds between groups. GPU 0 ran dense512 and moe768.
GPU 1 ran dense1024 and moe1b. Maximum relative L2 across the compared
outputs, input gradients and aggregate parameter gradients was 0.319%.
Changed-input graph replay also passed the 1% limit.

The earlier Quick schedules predate the search changes. Thorough used
an independent 32-trial-cap search from this investigation, before the
final opening order changes. We replayed the selected schedules together.
Each budget represents one search per shape. Ratios near 100% indicate
similar throughput. These runs do not estimate variation across cold starts.

Quick often fitted just two trials before confirmation. Earlier access
to ping-pong dense GEMMs, persistent expert weight gradients and parallel
routing mattered at that budget. Quick routing search time fell from
16.91 to 13.30 seconds on moe768 and 17.63 to 12.30 seconds on moe1b.
The dense1024 MLP took 15.36 seconds including confirmation against a
soft 15-second allowance.

### MXFP8 projection search

The [projection measurements](projection_search_5090.csv) cover all five
attention shapes under Balanced, with zero and 32 MiB of extra scratch.
The benchmark holds QKV precision and output storage at MXFP8. Each
finalist competes against the original QKV schedule on the same attention
plan. Only packed moe512 with 32 MiB allowed promoted a different schedule.
Packed scales and a four-way FP32 weight-gradient split took 253.3 µs
versus 261.8 µs for complete attention including backward (1.034×).
On moe1b, a two-way split improved the isolated projection by 3.4% but
the best combination improved complete attention by only 1.3%.

On the six-image moe512 pack, a fresh process loaded the selected schedule
and compared it with the original GEMMs on the same panel. Compiled block
forward and backward improved from 0.9711 to 0.9640 ms (1.008×). All four
groups favored the new schedule by 0.55–0.92%. Incremental peak allocation
rose by 1.44 MiB. Outputs matched exactly and aggregate parameter gradients
differed by 0.0026% relative L2. See the `projection_seed` rows in the
[block measurements](model_search_5090.csv). This packed run only compared
projection schedules at Balanced effort.

For fresh comparisons, keep separate effort roots. The CLI reports
Thorough divided by the reference throughput. Invert those ratios for
the retention columns above. The projection control pins the chosen
panel, storage and projection grouping and changes only the GEMM schedule.

```bash
python -m benchmarks.model_autotune dense1024 autotune_logs/fast --effort quick
python -m benchmarks.model_autotune dense1024 autotune_logs/medium --effort balanced
python -m benchmarks.model_autotune dense1024 autotune_logs/deep --effort thorough --compare-quick autotune_logs/fast
python -m benchmarks.model_autotune dense1024 autotune_logs/deep --phase verify --effort thorough --compare-balanced autotune_logs/medium
python -m benchmarks.model_autotune moe512 autotune_logs/medium --recipe projected_scratch --control projection_seed
```

### CuTe attention core search

The control keeps the same projection GEMMs, precision, output storage,
scratch policy and panel as the winner. Only CuTe forward and backward
scheduling changes. These are fullgraph compiled forward **and backward**
CUDA graph replays. A fresh process loaded each winner. The [raw timings
and calibration results](attention_autotuning/projected_core_5090.json)
include all four interleaved groups and changed-input checks.

| Attention workload | Original µs | Tuned µs | Speedup |
|---|---:|---:|---:|
| dense1024, causal GQA128, MXFP8 projections | 947.8 | 890.3 | 1.065× |
| dense1024, causal GQA128, BF16 projections | 1143.8 | 1084.4 | 1.056× |
| moe512, packed bidi MHA64, MXFP8 projections | 293.1 | 285.5 | 1.026× |
| moe512, 32 MiB scratch allowed on both arms | 255.0 | 247.1 | 1.032× |
| moe512, two-pack calibration, original pack | 292.8 | 284.6 | 1.028× |
| moe512, two-pack calibration, uneven pack | 301.9 | 295.1 | 1.024× |

The two packs each contain 4,096 tokens. The second uses lengths
`[0, 1250, 31, 1599, 1010, 206]` with the same 1,600 bound. Independent
calibrations on the two cards selected 64-row forward tiles on both and
differed on the backward traversal. All six timing comparisons favored
the challenger in all four groups with four-second gaps. Two comparisons
showed timing variation across groups. Maximum relative L2 difference
across outputs and individual gradients was below 0.047%.

For dense1024, sharing a KV tile between two query heads gave the best
measured GQA schedule. The **complete block** improved from 2.727 to
2.670 ms (1.021×). For packed moe512 the block improved from 1.005 to
0.999 ms (1.006×). The smaller gain held across all four groups.
Incremental step peak was unchanged for dense1024 and 1.44 MiB higher
for moe512. These are single-block measurements on two local RTX 5090s,
excluding startup, optimizer and data loading.

Dense512, moe768 and moe1b kept their original attention cores. The
303M model now has 20 distinct single-coordinate challengers after panel
selection. Balanced screened five with MXFP8 projections. A wider sweep
and 11 additional staged-statistics experiments also retained its native
backward. No default precision or storage mode changed.

To repeat a full-block comparison on an idle GPU, use a fresh cache root.
The `core_seed` control keeps QKV tuning enabled. The tuner may select the
original core, in which case the two arms use the same schedule.

```bash
python -m benchmarks.model_autotune dense1024 autotune_logs/core --effort balanced --recipe projected --control core_seed
python -m benchmarks.model_autotune moe512 autotune_logs/core --effort balanced --recipe projected --control core_seed
```

## Earlier RTX 5090 block and precision results

The five public training blocks were retested after changing the implicit SwiGLU incumbent and selecting outer CUDA graph timing. These runs used balanced effort with two finalist rounds. [Raw paired samples, gradients, memory and winner IDs](model_stack_5090.csv) cover the reruns. The two GPUs split the workload by model as in the original matrix.

| Model | Tuned ms vs BF16 | BF16 ms | Speedup vs BF16 | Speedup vs RTX off | Forward live MiB, RTX / BF16 | Step peak MiB, RTX / BF16 |
|---|---:|---:|---:|---:|---:|---:|
| dense512 | 0.375 | 0.386 | 1.029× | 1.110× | 15 / 44 | 57 / 80 |
| dense1024 | 2.993 | 4.068 | 1.358× | 1.098× | 97 / 292 | 288 / 386 |
| moe512 | 1.051 | 1.311 | 1.247× | 2.372× | 45 / 122 | 141 / 158 |
| moe768 | 8.054 | 10.297 | 1.278× | 2.145× | 493 / 1232 | 1529 / 1412 |
| moe1b | 12.997 | 15.201 | 1.170× | 3.105× | 564 / 1425 | 1767 / 1563 |

Each speedup comes from its own interleaved comparison. The block includes both normalizations and residuals, attention and projections, plus the MLP or router and experts. The BF16 control uses compiled PyTorch linear, SDPA, SiLU and batched expert GEMMs. It shares the calibrated RTX router to keep the routing algorithm fixed. Uniform sequences use one SDPA call. The irregular six-image workload uses one call per image. The RTX off control keeps the normal MXFP8 attention core and MLP, with BF16 QKV and O projections. The large MoE ratios against off include the cost of its generic router.

Memory is incremental allocation above the already resident block, inputs and upstream gradient. A separate warmed compiled call measures live bytes after forward and peak allocation through backward with returned gradients. These numbers exclude CUDA graph pools allocated during subsequent capture. Across the five BF16 comparisons, output relative L2 differences were 0.29–1.11%, input gradient differences 0.45–1.57%, and combined parameter gradient differences 6.54–7.89%. Cross-precision differences are diagnostics. Same-recipe schedule comparisons and changed-input replay each enforce a 1% limit.

### Dense storage and fusion

| Model | Alternative vs tuned recompute | Speedup | Live after forward MiB | Peak MiB |
|---|---|---:|---:|---:|
| dense512 | Saved MXFP8 | 1.059× | 14.86 → 17.95 | 57.02 → 57.02 |
| dense1024 | Saved MXFP8 | 1.112× | 96.75 → 119.94 | 287.17 → 197.94 |
| dense512 | Residual + RMSNorm + prequant, fused checkpoint backward | 0.982× | 14.86 → 12.86 | 58.02 → 54.54 |
| dense1024 | Residual + RMSNorm + prequant, fused checkpoint backward | 1.039× | 96.75 → 81.25 | 287.17 → 284.25 |

The saved path retains the gated E4M3 product with one E8M0 code per 32 channels for down dW. The additional live bytes scale with depth. A lower single-block peak can coexist with a higher full-stack peak. Saving and fused checkpointing are separate choices.

The initial compiled fused comparison failed the numerical gate with 2.86% and 2.99% parameter gradient differences. Generated Inductor code kept the skip addition in FP32 for the next RMS reduction. The CuTe producer rounds this sum to BF16. Enabling `emulate_precision_casts` on **both** arms of the fused comparison gave identical forward outputs and at most 0.022% aggregate parameter gradient difference. The fused timings use that setting. The other rows use normal compiler settings.

### MXFP8 projections

The projected recipe enables MXFP8 Q/K/V GEMMs and row-scaled MXFP8 attention output for the output GEMM. The output projection backward stays BF16. Each pair uses the same tuned FFN. The attention tuner can choose a different plan for the new precision. These measurements cover both changes together.

| Model | Tuned ordinary ms | Projected ms | Speedup | Output relative L2 | Parameter gradient relative L2 |
|---|---:|---:|---:|---:|---:|
| dense512 | 0.367 | 0.354 | 1.037× | 0.38% | 4.38% |
| dense1024 | 2.986 | 2.842 | 1.051× | 0.61% | 3.48% |
| moe512 | 1.053 | 1.004 | 1.048× | 0.32% | 6.78% |
| moe768 | 8.045 | 7.464 | 1.078× | 0.37% | 10.07% |
| moe1b | 13.002 | 12.470 | 1.043× | 0.39% | 5.69% |

The largest gradient difference occurred on moe768. Its router receives changed inputs, so this comparison includes any resulting changes to discrete expert assignments. It does not isolate the cause of the gradient difference. Keep projection precision explicit until matched training can establish its effect on learning.

We also timed MXFP8 projections **together with saved MXFP8 SwiGLU** directly against compiled BF16. The speedups held across all four timing groups. Both dense combinations passed full-depth synthetic forward and backward checks.

| Model | BF16 ms | Combined ms | Speedup (group range) | Peak MiB, BF16 → combined | Parameter gradient relative L2 |
|---|---:|---:|---:|---:|---:|
| dense512 | 0.387 | 0.351 | 1.102× (1.083–1.107×) | 80.20 → 31.45 | 6.97% |
| dense1024 | 4.062 | 2.557 | 1.588× (1.588–1.589×) | 386.13 → 196.25 | 6.79% |

For the full-depth **eager** forward and backward, peak allocation including resident weights increased from 306.35 to 354.64 MiB on dense512 and from 2377.86 to 2496.96 MiB on dense1024 when switching from ordinary RTX to the combined recipe. The block table uses compiled BF16 as the reference and measures incremental allocation. Budget memory using the actual training stack.

### Reproduction

Use the same visible GPU and root for a model and all its controls. The second command reuses compatible winners. To compare an alternative against the tuned ordinary block, prepare the ordinary block first.

```bash
export CUDA_VISIBLE_DEVICES=0
python -m benchmarks.model_autotune all autotune_logs/models-balanced
python -m benchmarks.model_autotune all autotune_logs/models-balanced --control bf16
python -m benchmarks.model_autotune dense512 autotune_logs/models-balanced --recipe saved --control ordinary
python -m benchmarks.model_autotune dense1024 autotune_logs/models-balanced --recipe fused --control ordinary
python -m benchmarks.model_autotune all autotune_logs/models-balanced --recipe projected --control ordinary
python -m benchmarks.model_autotune dense512 autotune_logs/models-balanced --recipe projected_saved --control bf16
python -m benchmarks.model_autotune dense1024 autotune_logs/models-balanced --recipe projected_saved --control bf16
```

## Original measurements before the tuning fix

Two local RTX 5090s, Torch 2.15.0+cu132, CuTe DSL 4.9. Each row compares schedules on the same GPU, with moe512 and moe1b on GPU 1 and the others on GPU 0. Each pair uses identical weights, inputs and upstream gradients. The baseline pins the same public modules with `autotune="off"`. The NVFP4 variant changes the routed expert backend on the 303M model. Its routed expert schedule is fixed.

| Workload | Off ms | Thorough ms | Quick / off speedup | Thorough / off speedup | Thorough / quick speedup | Full model peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| dense512 | 0.404 | 0.404 | 1.007× | 0.999× | 0.989× | 0.31 |
| dense1024 | 3.281 | 2.989 | 1.007× | 1.098× | 1.089× | 2.32 |
| moe512 | 2.526 | 1.224 | 2.061× | 2.064× | 1.012× | 0.67 |
| moe768 | 17.207 | 7.988 | 1.177× | 2.154× | 1.829× | 6.45 |
| moe1b | 40.146 | 12.758 | 2.318× | 3.147× | 1.366× | 11.49 |
| moe768 NVFP4 | 13.340 | 6.967 | 1.018× | 1.915× | 1.896× | 9.04 |

Each speedup column comes from an independent paired test. [Group timings and winner IDs](model_autotune.csv) include the 32 samples per comparison. A is the reference and B the challenger. CUDA events measure graph replay in ABBABAAB, BAABABBA, BAABABBA, ABBABAAB order, with four seconds between groups. Divide the two within-group median times B/A and take the reciprocal of the median ratio. The time columns show medians of group medians for the direct thorough versus off run.

Timings cover one fullgraph-compiled block forward and backward. Full-depth checks use synthetic token IDs and targets and verify finite loss and gradients for every parameter. Peak allocated memory covers this eager forward and backward, including the resident weights. Optimizer state, training convergence and end-to-end throughput are outside this measurement. The 303M public module test uses different routing and training settings from the specialized sequence trainer.

## What changed

- A targeted balanced versus quick rerun measured 1.089× on dense1024, 1.825× on moe768 and 1.344× on moe1b. These three results motivate the balanced benchmark default. The small shapes only received quick and thorough searches.
- The causal GQA shape selected attention plan 29. All bidirectional shapes selected plan 27. The dense MLP weight gradient reduction tiles were 512 and 2048.
- With thorough search each MoE selected a different expert and routing configuration. The 32-expert shape used row-broadcast affinity, one-stage preload for the expert down projection and an on-chip shared MLP. The 100-expert shape used scalar affinity, two-stage interleaved down projection and a prequantized shared MLP.
- Quick search on moe768 measured the native wide warp routing candidate at 0.720 ms. The confirmation deadline expired, leaving the 6.771 ms incumbent. Thorough search confirmed 0.723 ms. On moe1b quick also retained its incumbent after the deadline. These tests use two finalist rounds and disable BF16 weight-gradient alternatives. Quick, balanced and thorough have soft per-component budgets of 15, 30 and 90 seconds. Cold compilation and cache state can change how far search gets.
- Across direct thorough versus off checks, relative L2 differences stayed below 0.73% for output, input gradient and aggregate parameter gradients. After changing inputs and upstream gradients, replay differed from a fresh call to its own compiled program by at most 0.0042% on those measures. The benchmark stops above 1% in any category. This is a schedule comparison with the same numerical recipe. It does not establish accuracy against a high-precision reference.

To retest a missed confirmation on one GPU, keep the two cache roots separate and use the same visible device throughout.

```bash
export CUDA_VISIBLE_DEVICES=0
python -m benchmarks.model_autotune moe1b autotune_logs/models-quick --effort quick
python -m benchmarks.model_autotune moe1b autotune_logs/models-thorough --effort thorough --compare-quick autotune_logs/models-quick
python -m benchmarks.model_autotune moe1b autotune_logs/models-thorough --effort thorough --phase verify
python -m benchmarks.model_autotune moe768 autotune_logs/models-thorough --effort thorough --backend nvfp4
```
