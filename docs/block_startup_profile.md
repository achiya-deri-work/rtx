# Autotuning after P4 · 22 December 2026

[Follow-up measurements](tuning_followup.md) cover the routing discrepancies, confirmation policy, executable reuse and selective refinement.

[Recorded graphs, timing groups, journals and compiler traces](block_startup_profile.json.gz) · [Model shapes](model_autotune.md) · [Preflight options](transformer_autotuning.md) · [P4 budget experiment](preflight_budget.md)

## Selected schedules against tuning disabled

Both arms run the same training block, including attention projections, RMSNorm, residuals, routing, shared experts where present and backward. Each row uses one RTX 5090. Times are CUDA Graph replay milliseconds. Speedup uses the reciprocal median of within-group candidate/control latency ratios. A passing row requires every output, input gradient and individual parameter gradient to match within 1% relative L2, including a second batch and upstream gradient. Each graph also has to match fresh execution of its own compiled function.

| Model | Tokens | Off ms | Tuned ms | Speedup | Range across groups | Worst tensor error |
|---|---:|---:|---:|---:|---:|---:|
| Dense 512 | 2,048 | 0.405 | 0.349 | 1.161× | 1.159–1.162× | 0.408% |
| Dense 1024 | 8,192 | 3.291 | 2.936 | 1.121× | 1.117–1.125× | 0.419% |
| Packed MoE 512 | 4,096 | 2.544 | 1.017 | 2.500× | 2.499–2.503× | 0.587% |
| MoE 768 (303M) | 30,720 | 16.767 | 13.826 | 1.213× | 1.212–1.213× | 0.324% |
| MoE 1B (100M active) | 25,600 | 41.488 | 13.388 | 3.099× diagnostic | 3.098–3.099× | Failed |

These are block measurements. Embeddings, LM head, optimizer, data delivery and convergence are outside the experiment. The baseline uses the ordinary untuned MXFP8 configuration. Claims about improvements over previous releases would require a different comparison.

## Startup

Each cold run used Quick component tuning, two finalist rounds, four block challengers at most, BF16 dW alternatives disabled and 128 MiB for extra saved activations across depth. The FFN column includes routing and routed experts for MoE. The first compiled block can trigger the separate shared MLP search. The remaining refinement column includes other captures, comparisons and correctness checks. The final graph column covers compiled warmup, capture and first replay of the selected block. Small setup overheads and rounding account for residual differences.

| Model | Attention s | FFN s | First block s | Remaining refinement s | Final graph s | Cold ready s | Reload lookup s | Reload ready s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense 512 | 7.24 | 34.34 | 2.22 | 3.09 | 0.23 | 47.15 | 0.265 | 10.53 |
| Dense 1024 | 9.18 | 20.27 | 1.77 | 3.51 | 0.30 | 35.05 | 0.245 | 10.35 |
| Packed MoE 512 | 7.61 | 28.83 | 23.80 | 9.83 | 2.74 | 72.85 | 0.148 | 19.48 |
| MoE 768 | 9.12 | 34.86 | 8.16 | 14.43 | 2.96 | 69.61 | 0.156 | 14.39 |
| MoE 1B | 10.53 | 37.56 | 37.72 | 17.94 | 4.50 | 108.34 | 0.153 | 19.15 |

The cold and reload columns each include lookup and graph preparation. Reload reuses the winner directory and compiler cache paths in a separate process. The 1B initial reload reached graph capture but failed comparison. Its table entry uses the instrumented repeat with retained caches. Setup excludes Python startup, imports and fixture construction. One observation per cell is insufficient for a tail estimate.

The saved dense512 schedule charged 24.75 MiB over eight layers. Dense1024 required 272.25 MiB across twelve layers for the saved recipe, so this run stayed on recompute. Refinement over the independent component winners found an internal 1.049× dense512 gain and 1.006× packed MoE512 gain. Other blocks kept the independent schedules. In particular, MoE 1B spent 55.66 seconds in whole-block search. The 37.72-second first block includes work that would otherwise occur at first use.

Charging all cold time to tuning and assuming identical gains at each repeated layer gives roughly 105k, 8.3k, 6.0k and 3.0k steps to recover that cost for the four passing rows in table order. This is an illustrative estimate using the median of the four per-block time differences times depth. The off arm also needs to compile, and the whole model may scale differently.

## Why the 30-second comparison varies

Dense512 took 29.84 s in preflight, skipped saved activations and ran at 0.952× the uncapped plan. The global budget is soft. On packed MoE512 the 30-second trial returned independent components after 36.34 s, before shared expert compilation. The reference-first comparison ran at 0.828×. A separate standalone cold capped run took 36.60 s for preflight and 23.83 s for its first graph, reaching 60.44 s total. It chose the same shared MLP as the uncapped control.

| Packed shared MLP | Candidate wall seconds in order | Selected schedule |
|---|---|---|
| Full search | 3.03, 3.29 | Confirmed improvement |
| Capped, reference compiled first | 3.03, 0.55, 1.54, 6.67 | Incumbent after deadline |
| Capped, standalone | 3.02, 3.27 | Confirmed improvement |

The reference-first path saw a 0.087 ms proposal but kept a 0.276 ms incumbent. Cheap early trials led to another expensive admission. This is consistent with a warm compiler path distorting the time estimate. The observation does not establish a repeatable 17% penalty from the cap alone. The [earlier single-swap experiment](preflight_budget.md) recovered nearly all the execution gap with the control shared MLP.

## Ordinary first-hit trace

These additional runs use the [original P0 profiler](tuning_startup.md) and ordinary component selection. The packed case is the nine-image skewed workload. Times partition host wall time and include waits. CuTe includes preprocessing, IR generation, compiler passes and backend work. Builds count completed CuTe pass calls and Triton cache misses.

| Workload | Cold s | CuTe s | Triton s | Cold builds | Reload s | Reload CuTe s | Reload builds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense512 Thorough | 66.06 | 33.26 | 9.62 | 128 | 4.34 | 2.89 | 16 |
| MoE512 skew Quick | 49.97 | 17.16 | 9.39 | 218 | 10.96 | 8.16 | 58 |

Every distinct reload build fingerprint appeared in the corresponding cold trace, 16/16 dense and 57/57 packed. This motivates executable reuse with full compatibility checks. Input fingerprints alone cannot establish binary compatibility. Dense local proposals took 78 ms in total. Candidate pool construction still cost 2.85 seconds on the packed case.

## Hard routing and numerical checks

The ordinary model comparison reports aggregate parameter-gradient relative L2. This profile additionally checks each tensor, including separate virtual expert projections. That distinction changes the conclusion for two comparisons. The diagnostic reruns retained both batches and replayed the compiled attention, residual normalization and router prefix with one schedule changed at a time. A changed token has a different set of experts after repair. Reordering identical assignments does not count.

| Diagnostic | Batch | Changed tokens | Combined parameter gradient error | Largest expert matrix error |
|---|---:|---:|---:|---:|
| 1B tuned vs off | 1 | 20 / 25,600 | 0.802% | 8.28% |
| 1B tuned vs off | 2 | 33 / 25,600 | 0.984% | 9.00% |
| 303M alternate router vs selected | 1 | 4 / 30,720 | 0.542% | 3.49% |
| 303M alternate router vs selected | 2 | 0 / 30,720 | 0.141% | 0.170% |

On 1B, attention changed 3,874 and 3,590 BF16 values entering the FFN. With the same tuned router, changing only the attention schedule reproduced all 20 and 33 token changes. With the off attention path fixed, switching the router changed zero assignments. The largest first-batch relative L2 was **28.69 as a ratio** on the router score bias, followed by 0.290 on the logit scale. The archive lacks the corresponding absolute gradient norms, so magnitude and training impact remain unresolved. On the second batch even matching router schedules across full blocks left expert 4's down gradient 9.00% apart. Both graphs matched fresh execution of their own schedules. An independent repeat measured 3.097× with the same numerical failure.

On 303M, the routing session ran 15.52 s and missed confirmation. The isolated candidates took 6.569 and 0.701 ms. Keeping the selected attention, expert schedule and affinity layout, the alternate routing configuration cut the whole block from **13.814 to 7.869 ms**, a diagnostic **1.756×**. It changed the token sets for experts 17, 26, 51 and 56 in batch one. The input to routing matched exactly. The candidate changes several settings together, including Sinkhorn sharding, quota handling and metadata construction. No specific kernel can claim the entire gain. The candidate was never installed.

## Next work

1. Separate sensitivity to changed hard assignments from arithmetic error. For the two failed comparisons, hold assignments fixed for backward and record per-parameter absolute norms, score margins, input perturbations and assignment deltas over more packs. Retain the current qualification gate.
2. Prioritize the 303M router and packed shared MLP. Reserve a complete timed comparison before expensive exploration. Track cold and warm candidate cost separately and test candidate order reversals.
3. Reduce repeated compilation on reload. The ordinary traces locate much of that cost in CuTe. Measure through usable replay and validate binary identity before enabling more reuse. For the 1B block, investigate the cost of warming the shared expert during the first full capture.
4. Defer more work on local proposal generation or broader block search. Three of five searches kept the independent winners, and the proposal loop is already small on the traced dense case.

## Reproduce

The source was the working tree on top of `85452cb`, with P0 through P4 present. The archive records the RTX source fingerprint and the Torch 2.15.0+cu132, Triton 3.9.0 and CuTe DSL 4.9.0 environment. GPU 0 ran both dense blocks and 1B. GPU 1 ran the other two. Each physical GPU handled one case at a time. The GPUs shared host resources. Measurements used one Inductor compile thread, fixed seed 810, FP32 RMSNorm, BF16 residuals, MXFP8 attention and FFNs, and BF16 dW alternatives disabled. Each timed comparison used ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four seconds between groups.

Use an idle GPU and separate compiler directories per cold experiment. Reuse those paths for the corresponding reload. The original environment warned that PyTorch's auxiliary JIT kernel disk cache directory was unavailable, including in the prior P4 measurements. The CuTe, Triton, Inductor, CUDA and RTX paths were separate. Set the cache paths before starting Python.

```bash
export CUDA_VISIBLE_DEVICES=1 TORCHINDUCTOR_COMPILE_THREADS=1 OMP_NUM_THREADS=1
export CUTE_DSL_USE_EXTENSION_COMPILER=1
model=moe768
root=$(mktemp -d)
export TORCHINDUCTOR_CACHE_DIR="$root/inductor" CUTE_DSL_CACHE_DIR="$root/cute"
export TRITON_CACHE_DIR="$root/triton" CUDA_CACHE_PATH="$root/cuda"
export RTX_MXFP8_CUTE_CACHE_DIR="$root/rtx-cute"
python -m benchmarks.profile_block_startup "$model" "$root" cold --ready --refinement full
python -m benchmarks.profile_block_startup reload "$model" "$root" reload
```

The reload requires an unchanged winner cache, matching source and a block cache hit. To investigate a discrepancy, append `--diagnostic` to the reload command with a new output name. This retains a failed cross-plan comparison with `qualified=false` and still requires accurate same-plan replay. To check a routing candidate, also supply `--router-trial` with the configuration ID from the local routing journal. Timings in that mode compare the selected schedule against the challenger. Use the [preflight commands](preflight_budget.md) with `benchmarks.profile_block_startup` for the cold budget arms. Use [the first-hit profiler](tuning_startup.md) for the two ordinary traces.

The archive stores model records under `models` and exclusive compiler traces under `ordinary`. Raw block intervals overlap. For instance, compilation inside capture is already included in capture time. The CPU replay test checks the timing summaries, numerical gates and exclusive accounting.
