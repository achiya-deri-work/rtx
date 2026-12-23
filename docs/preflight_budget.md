# P4 · How much startup work can we avoid?

Keep the normal component effort for training. Reuse compatible partial block searches when extending a trial limit. Two isolated compiler workers are worth exploring for offline batches of independent shapes. They remain an explicit benchmark option. A tight wall budget traded away too much throughput on the two training blocks tested.

[Measurements and event logs](preflight_budget_5090.json.gz) · [Block API](transformer_autotuning.md) · [P3 shortlist](shortlist_study.md)

The [five-model reprofile](block_startup_profile.md) includes fresh-process comparisons against tuning disabled, an isolated capped run and numerical checks for hard routing.

## Independent packed GEMMs

Two RTX 5090s each ran four cold batches of the eight P3 held-out GEMMs. GPU 0 used the worker counts 1, 2, 2, 1 and GPU 1 used the reverse. Each batch started fresh processes with separate compiler caches. Each shape tried the same four candidates in order. The first two came from the standard opening and the last two from retrieval. Every attempt ran and every selected schedule had two fresh graph checks. No speculative candidates were compiled.

| Per cold batch | One worker | Two workers |
|---|---:|---:|
| Median wall time including process startup and exit | 21.05 s | 12.66 s |
| Empirical p95 wall time | 21.43 s | 13.05 s |
| Peak summed worker RSS, median | 1.82 GiB | 3.38 GiB |
| CuTe compiler calls including helpers | 62 | 63 |
| Sum of compiler durations | 14.95 s | 15.07 s |
| Time with both workers compiling | 0 s | 6.12 s |
| Total wait for exclusive GPU access | 0.3 ms | 528 ms |
| Per-shape median including waits | 2.21 s | 2.26 s |
| Per-shape empirical p95 | 2.58 s | 2.84 s |

Two workers saved **39.8%** of median batch time. Individual requests got slightly slower. Total compiler time rose about 0.8%. Each worker releases the GPU lease only after synchronizing and only for CuTe compilation. Timing, capture, correctness checks and all other work stay serialized. Event replay checks the exclusive intervals. RSS is sampled every 25 ms on Linux and counts shared pages in each process. Compiler calls include helper work duplicated across caches. The p95s describe four batches and 32 shape observations per arm, too few to estimate a production tail reliably.

The same winner appeared in 31 of 32 matched selections. For M=3072, N=768, K=896 on GPU 1 the faster schedule's two timing groups centered around 8.92 and 9.37 µs. Combined drift exceeded 3%. The fallback measured 22.52 µs against 10.23 µs for the serial choice. Independent serial reruns on both GPUs recovered the fast schedule. The benchmark flags affected shapes in `needs_recheck`. Rerun these serially before trusting the result. Recheck time is excluded from the table.

## Explicit training block preflight

Torch 2.15.0+cu132, CuTe DSL 4.9.0, one Inductor compiler thread and one GPU per case. Both width-512 blocks have depth eight, bidirectional MHA with eight heads, BF16 projections and MXFP8 attention. Dense uses 4 × 512 tokens and SwiGLU width 1536. MoE packs 256, 576, 1024, 1600, 256 and 384 tokens, top four of 32 width-128 experts and a width-256 shared expert. Quick effort allowed saved MXFP8 within 128 MiB, disabled BF16 dW and used two finalist rounds. The control allowed four block challengers with ordinary component budgets.

| Case | Setup | Paired speed vs uncapped control | Outcome |
|---|---:|---:|---|
| Dense control | 47.54 s | reference | Saved MXFP8 |
| Dense 30 s, cold with optional recipe admission check | 29.57 s | 0.949× | Recompute, two challengers |
| Dense earlier cache extended from two to four trials | 16.86 s | 0.969× | Saved MXFP8, two decisions reused |
| MoE control | 70.89 s | reference | Shared MLP improvement confirmed |
| MoE 30 s, cold | 36.73 s | 0.826× | Component winners only |
| MoE final continuation | 30.53 s | 0.835× | Two decisions reused, search exhausted |
| Same MoE plan with control shared MLP | 0.15 s cached lookup | 0.994× | Diagnostic swap after selection |

Each setup is a single process measurement excluding imports, module construction and subsequent paired verification. Continuation costs are incremental. In the earlier dense run a cold optional recipe took setup to 36.82 s. This motivated reserving a component time allowance before starting it. Its separate continuation took 17.98 s for two trials, then 16.86 s to extend. On MoE the intermediate continuations took 32.10 and 30.25 s. Building the baseline graph alone took 27.16 s on the last continuation. Repeated capped processes cost more in total than one full search.

The two MoE component caches held identical router, affinity and routed expert schedules. The shared MLP retained its incumbent in one run when confirmation hit its own deadline. The module owns that budget independently. The swap isolates the effect of its schedule on execution but cannot establish that a shorter block budget caused the timeout. Protecting confirmation for this case is the next priority. Changing attention alone recovered little.

Each paired result used equal initial parameters and inputs, compiled forward and backward, then two comparisons with changed inputs and upstream gradients. The worst per-tensor relative L2 error against the control was 0.0106% or less. Timings used ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps. The ratio is the reciprocal median of within-group candidate/control time ratios. These are synthetic block measurements, with no optimizer or convergence claims.

### Lookup and graph readiness

| Cache hit with cold compiler caches | Materialized lookup | Lazy lookup | Through graph capture, materialized | Through graph capture, lazy |
|---|---:|---:|---:|---:|
| Dense | 1.49 s | 0.27 s | 14.06 s | 14.12 s |
| MoE | 8.07 s | 0.15 s | 25.13 s | 27.84 s |

Forcing the attention branch and routing during lookup approximates the old path. Deferral saves unnecessary work when inspecting cached plans. When immediately building the first training graph, it shifted costs to warmup and showed no startup win. Each graph also replayed twice with finite outputs and gradients.

## Reproduction

Run on an idle GPU, outside capture, with a new output directory per independent experiment. Use fresh CUDA, CuTe, Inductor, Triton and RTX compiler cache directories for each process. Keep the block experiment root fixed when continuing a search.

```bash
export CUDA_VISIBLE_DEVICES=0 TORCHINDUCTOR_COMPILE_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.shortlist_overlap autotune_logs/p4/serial 1
python -m benchmarks.shortlist_overlap autotune_logs/p4/parallel 2
python -m benchmarks.shortlist_runtime autotune_logs/p4/recheck autotune_priors/packed_gemm_5090_retrieval.json retrieve 3 --mode cuda_graph

model=moe512
control=autotune_logs/p4/$model-control
trial=autotune_logs/p4/$model-trial
python -m benchmarks.preflight_budget "$model" "$control" cold --refinement full
python -m benchmarks.preflight_budget "$model" "$control" eagerready --ready --materialize --refinement full
python -m benchmarks.preflight_budget "$model" "$control" lazyready --ready --refinement full
python -m benchmarks.preflight_budget "$model" "$trial" cold --seconds 30 --reference "$control" --refinement full
python -m benchmarks.preflight_budget "$model" "$trial" part --seconds 30 --trials 2 --refinement full
python -m benchmarks.preflight_budget "$model" "$trial" extended --seconds 30 --reference "$control" --refinement full
python -m benchmarks.preflight_budget "$model" "$trial" recovered --seconds 30 --reference "$control" --refinement full
python -m benchmarks.preflight_budget "$model" "$trial" matched --seconds 30 --reference "$control" --match-shared --refinement full
```

Use `dense512` for the dense case and omit the shared swap. Clock-based admission may stop at different points. The archive includes the earlier dense runs under `dense512-capped` and the revised admission run under `dense512-final/validation`. The CPU test in `tests/test_preflight_budget.py` replays the lease and paired timing summaries.
