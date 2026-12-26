# Block tuning follow-up · 22 December 2026

[Raw timings, winning configurations and per-tensor checks](tuning_followup.json.gz) · [Previous five-model profile](block_startup_profile.md)

The 303M MoE block went from **13.86 to 10.38 ms** in a direct routing comparison. A clean Quick search then found the same approach on its own and delivered **1.620×** against tuning disabled. The 1B block needs more care. Its fast plan changed a few hard assignments, and the qualified alternative still requires explicit benchmark switches.

These are single-block forward and backward measurements on two local RTX 5090s with Torch 2.15.0, CUDA 13.2 and CuTe DSL 4.9.0. Each comparison uses one GPU, matched weights and inputs, and four interleaved CUDA Graph timing groups separated by four seconds. They exclude optimizer, data loading and convergence. Startup observations are single runs. The archive records separate source fingerprints for the original plans, scheduler changes and cache experiments.

## Hard routing

The six-batch probe records the inverse map in each captured graph. Each changed token counts once even if several top-k choices change. For the fixed comparison, both graphs use the same reference expert IDs but recompute transport, selected probabilities and backward. This also replaces the metadata implementation with a common differentiable reference. The separately compiled prefix reports score differences and top-k gaps. Its assignments occasionally differ from the full graph, so use the captured counts for attribution. The top-k gap alone cannot predict quota repair.

| Candidate | Tokens with changed experts | Worst ordinary relative L2 | Worst fixed relative L2 | Ordinary passes 1% |
|---|---:|---:|---:|---|
| 303M, wide router | 9 / 184,320 | 3.493% | 0.240% | No |
| 303M, preserve forward transport | 0 / 184,320 | 0.155% | 0.053% | Yes |
| 1B, prior Quick plan | 107 / 153,600 | 2,869% | 13.50% | No |
| 1B, seed attention alone | 12 / 153,600 | 6.650% | 0.291% | No |
| 1B, seed attention and preserve transport | 0 / 153,600 | 0.110% | 0.110% | Yes |

The 303M rows compare a router challenger with the prior selected router. The 1B control has tuning disabled. The jointly constrained 1B plan took 15.61 ms versus 41.40 ms, or **2.652×**, with assignment recording enabled. An independent selective search with the same forward constraints applied at reload, without assignment recording, passed two batches at 15.623 versus 41.489 ms, or **2.656×**. Both constrained runs use benchmark overrides. The 3.095× unconstrained result failed and remains excluded.

On the original 1B plan, the worst expert projection error fell from 9.33% to 0.302% with fixed IDs. The router score bias still failed on batch one. Its reference norm was 0.00520, candidate norm 0.14407 and difference norm 0.14927. Fixing the IDs reduced the difference to 0.000702. That leaves a real relative discrepancy on a small gradient. The gate remains 1% separately for each tensor. In the archive, each entry in `norms` is the reference, candidate and difference L2 norm in `tensors` order.

## Confirmation and proposal order

Quick tuning on long flat training pools that would begin with the wide radix proposal now tests the seed forward reduction first while retaining parallel backward, optimized assignment and metadata. Other schedules remain available to the search. This ordering does not guarantee identical assignments for every model. With a fresh 303M cache, the forward-preserving proposal won both confirmation rounds. The block took 10.355 ms versus 16.774 ms with tuning disabled. Maximum error was 0.334% across two batches.

After a material MLP improvement the admission estimate includes the two most expensive recent trials. Progressive MLP and routing searches with two eligible candidates can use up to the smaller of their reserved confirmation time and 20% of the family budget in extra time for confirmation. The additional time cannot buy another search trial.

On the six-sequence packed MoE control-first comparison, the shared MLP stopped after three proposals, confirmed all three twice and avoided the expensive fourth build. The capped block ran at 1.017 ms versus 1.026 ms uncapped, **1.009×**. The previous control-first run measured 0.828×. Treat the new result as parity. The soft 30-second preflight still took 37.00 seconds before final graph setup. A standalone cold capped run on the other 5090 took 36.75 seconds in preflight and 60.38 seconds through replay. Its shared MLP confirmed two finalists twice and matched the uncapped shared winner. This checks both startup orders on different cards, so it cannot isolate an order effect.

## Executable reuse

Set `RTX_CUTE_OBJECT_CACHE_DIR` before warming to enable the broader static cache on POSIX. Use a trusted private directory owned by your account with permissions 0700. These files execute native code. A checksum detects damage but cannot authenticate a writer. The directory has no eviction policy. The earlier `RTX_EXPERT_CUTE_CACHE_DIR` switch still covers just packed expert GEMMs and takes precedence for those kernels.

The broader switch covers selected static MXFP8 GEMMs, GLUs, MLPs, quantization, reduction, Sinkhorn and routing metadata factories. It also covers [D512 encoder kernels](nvfp4_goal/tuned_encoders/deployment/objects/README.md) including NVFP4 projections, fused SiTU, selected backward products and selected saved-operand launchers in both precisions. The key includes specialization arguments, the loading convention for optional capacity, compiler options, source, toolchain and device identity. Reuse is disabled by default. Enabling it for an entire search can save objects for losing proposals too.

Four fresh processes reused the same Quick component winners. Times include preparation, warmup and graph capture. The last control is the conservative comparison since the first process also warms compiler caches.

| Ordinary block | First control | Export | Reload | Last control | Saved vs last | Objects loaded | Preparation builds before → after |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense512 | 6.71 s | 5.60 s | 2.12 s | 4.93 s | 57% | 16 | 16 → 0 |
| Nine-image MoE512 | 18.31 s | 15.22 s | 8.81 s | 13.58 s | 35% | 36 | 58 → 26 |

All exported objects reloaded without rebuilding. Four packed objects first appeared during graph preparation, after the build trace. The other 26 builds are outside the cached set. Maximum per-tensor relative L2 across the four phases and two input and upstream gradient pairs was 0.0093%. The 64-replay means stayed within 0.364–0.365 ms for dense and 1.002–1.005 ms for packed. The benefit is startup time.

## Selective refinement

`rtx.tune_transformer_block(..., refinement="selective")` keeps the attention winner and the first FFN winner per storage or fusion recipe. One recipe bypasses whole-block refinement. This experiment used `"full"` as its default. [Subsequent qualification](block_qualification.md) enabled selective refinement by default. A skipped search also skips its cross-plan validation, so separately check the resulting graph against a reference before making a numerical claim.

| Block | Selective cold through first graph | Selective vs full replay | Maximum relative L2 |
|---|---:|---:|---:|
| Dense512 | 42.68 s | 0.361 vs 0.367 ms, 1.016× | 0.0069% |
| 303M | 55.12 s | 10.445 vs 10.453 ms, 1.001× | 0.0035% |

The two replay comparisons share each block's measured component cache. Dense selected 24.75 MiB of saved MXFP8 activations across eight layers, while full refinement kept recompute in this run. The 303M full cold run took 70.67 s in a separate fresh directory. The 15.55 s difference includes variation in component tuning. It is not an isolated timing of the skipped search.

The selective 1B preflight took 49.67 s and its first graph took another 38.03 s, for 87.69 s through replay. The shared MLP journal accounts for 14.15 s within that graph. The prior full search took 108.34 s through replay with 13.89 s in shared MLP tuning. Skipping challengers moves this work into first use. The rest of that interval includes compilation, warmup and capture.

## Reproduce

Use the [isolated compiler environment](block_startup_profile.md#reproduce) on an idle GPU. Use a new root for each workload and keep the compiler paths unchanged within a comparison. These commands show the selective comparison, a separate 1B constrained probe and the four-process cache test.

```bash
python -m benchmarks.profile_block_startup moe768 "$root/sel" cold --ready --refinement selective
python -m benchmarks.profile_block_startup moe768 "$root/sel" compare --refinement selective --compare-refinement

python -m benchmarks.profile_block_startup moe1b "$root/probe" cold --ready
python -m benchmarks.profile_block_startup reload moe1b "$root/probe" guided --diagnostic --fixed-routes 6 --seed-attention --preserve-forward

python -m benchmarks.profile_tuning_startup "$root/trace" --case moe512-skew --effort quick
python -m benchmarks.expert_executable_reuse "$root/trace" "$root/check" --case moe512-skew --all-static
```

For the unmodified comparison omit the two forward switches. For a router-only comparison provide `--router-trial` with an ID from the current journal. The archive uses `moe768/fixed4` and `fixed5` for the wide and forward-preserving comparisons, and `moe1b/fixed4`, `fixed6` and `fixed7` for the three 1B rows in order. The historic trials require their original component winners. A new search can choose different candidates.
