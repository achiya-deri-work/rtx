# Selective block tuning and routing qualification

[Measurements](block_qualification.json.gz) · [Earlier profile](block_reprofile.md) · [API](transformer_autotuning.md)

All five training blocks passed the 1% per-tensor relative L2 check against tuning disabled. The 1B block now selects a forward-preserving schedule automatically. The previous 3.097× result failed that check and stays excluded.

## Compiled forward and backward

| Block | Tokens | Off ms | Tuned ms | Off / tuned | Worst relative L2 | Cold ready s | Reload ready s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense512 | 2,048 | 0.390 | 0.336 | 1.162× | 0.408% | 44.20 | 10.37 |
| Dense1024 | 8,192 | 3.290 | 2.937 | 1.121× | 0.419% | 31.03 | 10.41 |
| Packed MoE512 | 4,096 | 2.584 | 1.054 | 2.450× | 0.585% | 60.30 | 16.89 |
| 303M MoE | 30,720 | 17.257 | 10.687 | 1.615× | 0.334% | 55.01 | 13.83 |
| 1B MoE, 100M active | 25,600 | 41.439 | 15.619 | 2.653× | 0.110% | 97.17 | 20.34 |

Each row compares the two plans on the same RTX 5090. GPU 0 ran Dense1024, 303M and 1B. GPU 1 ran Dense512 and packed MoE. We used Torch 2.15.0+cu132, CUDA 13.2, CuTe DSL 4.9, Quick, two finalist rounds, up to four block challengers and a 128 MiB extra activation allowance across depth. BF16 dW alternatives and object caching were disabled. Runs used successive working-tree snapshots based on `85452cb`. Each record includes its source fingerprint. Earlier profiles used different card assignments for some rows.

Times cover one graph-replayed block with backward. The speedup is the reciprocal median of the four within-group latency ratios. The orders were ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps. Graphs were checked against fresh execution and each other on two input and upstream gradient pairs, separately for output, input gradient and every parameter gradient. Ready times include preflight and preparation through the first graph in separate processes. These are single startup observations. Dense512 took longer to reload than in the earlier profile (10.37 versus 4.99 s). The measurements exclude the optimizer, data pipeline, whole-stack throughput and training convergence.

## What changed

**Hard routing.** Both refinement modes check expert sets on the supplied input and a seeded second input. On disagreement the plan pins seed attention, affinity and forward transport, preserving optimized routing backward and expert kernels when they pass validation. A remaining assignment discrepancy or failed compiled gradient comparison falls back to seed schedules. Only successful schedule qualifications persist. Preflight repeats the hard checks on every lookup. A fresh 1B process took 5.21 s in preflight versus 28.53 s in an earlier run that repeated gradient qualification. Total time to the graph fell from 32.68 to 20.34 s.

The separate six-batch diagnostic recorded assignments inside both full graphs. Across 153,600 token rows, zero changed expert sets. Worst tensor error was 0.110% and speedup was 2.652×. Reconstructing assignments in a separately compiled prefix disagreed with recorded ordered IDs on 2 and 18 rows summed across arms in batches two and five. The full graphs are the source of truth. Eager probes alone cannot guarantee agreement across all weights, builds or packs. Use `cache_behavior="refine"` to repeat the gradient checks when a repair is needed.

**Saved MXFP8 MLP.** The saved recipe now estimates the cost of its fourth structural trial from the recent median while retaining a reserve for paired confirmation. It resumes the conservative estimate afterward. Dense512 confirmed schedule `5a475cfa7b04818560b0cf85` in two rounds, using 24.75 MiB across eight layers. Its previous three-trial run reached 1.108×. The packed and 1B shared MLP searches each stopped after two trials and completed four finalist evaluations.

**Packed executable reuse.** On a separate nine-image skewed pack the optional static object cache covered the remaining 26 CuTe requests. The reuse process loaded 58 objects during preparation and four during graph setup with zero CuTe builds. The fresh export cost 16.76 s through capture. Reuse cost 5.31 s, down from 8.86 s with partial coverage and 13.72 s with reuse disabled after warming compiler caches. The worst per-tensor error against the control was 0.0082% or less. Only enable `RTX_CUTE_OBJECT_CACHE_DIR` for a private, trusted directory. Variable capacity variants outside the audited static signatures still compile normally.

The initial 64-replay means were 1.063 ms cached and 1.003 ms rebuilt in two runs. With both processes resident, serialized and warmed for eight replays before each 128-replay sample, both measured 1.005 ms (0.99984×). The first short window remains slower. The paired result supports a startup benefit with steady-state parity. The paired check used a temporary coordinator that allowed only its own second worker alongside the first. The repository's ordinary benchmark still requires an idle GPU.

**Selective refinement.** The default keeps one measured candidate per dense storage or fusion recipe and skips redundant block trials when only one recipe remains. On the same packed components, full search required 23.60 s of preflight versus 5.78 s selective. Full changed the attention schedule and won all four groups at 1.025 versus 1.031 ms. This 0.55% edge repays the observed 17.82 s difference after roughly 386,000 updates at eight identical layers, assuming linear scaling. Use `refinement="full"` when that tradeoff makes sense. Earlier [dense and 303M comparisons](tuning_followup.md#selective-refinement) provide additional context.

## Reproduce

Use the [isolated compiler directories](block_startup_profile.md#reproduce) and a fresh root per [model](model_autotune.md). Keep the paths fixed across processes. For 1B, run the six-batch diagnostic before the ordinary reload to match the recorded order.

```bash
python -m benchmarks.profile_block_startup "$model" "$root" cold --ready
if [ "$model" = moe1b ]; then
    python -m benchmarks.profile_block_startup reload "$model" "$root" diagnostic --diagnostic --fixed-routes 6
fi
python -m benchmarks.profile_block_startup reload "$model" "$root" standard
if [ "$model" = moe512 ]; then
    python -m benchmarks.profile_block_startup "$model" "$root" compare --compare-refinement
fi
```

For the static cache, use separate empty directories and keep the compiler caches warm across the four verification phases.

```bash
python -m benchmarks.profile_tuning_startup "$trace" --case moe512-skew --effort quick
python -m benchmarks.expert_executable_reuse "$trace" "$check" --case moe512-skew --all-static
```

The archive contains the five cold and reload pairs, 1B ordinary and diagnostic records, pre-persistence trial, MLP journal summaries, same-component comparison, object phases and warmed paired samples. The archive test in `tests/test_block_tuning_followup.py` checks timings and numerical limits.
