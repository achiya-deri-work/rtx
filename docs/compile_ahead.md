# Parallel CuTe compilation for autotuning

For the latest HOME measurements, see [adaptive search](#adaptive-search-on-home-rtx-5090s). The original fixed pool starts with four workers and depth two. On the 12-core 9900X, six workers gave the highest measured CPU export rate. Share the scope across components so you pay for worker imports once. Leave it off for deployment, warm winners and isolated small kernels.

Set the object directory before launching Python. Use a trusted, private directory owned by the current user (mode 0700). Leave `RTX_EXPERT_CUTE_CACHE_DIR` unset. The files contain executable machine code. The checksum detects damage and does not authenticate an untrusted cache. Keep the device, environment and source tree fixed within a scope. Enter the scope outside CUDA capture. POSIX only.

```bash
export RTX_CUTE_OBJECT_CACHE_DIR="$HOME/.cache/rtx/compile-objects"
mkdir -p -m 700 "$RTX_CUTE_OBJECT_CACHE_DIR"
```

Wrap the existing tuning call in the training script.

```python
import rtx
from rtx.autotune import compile_ahead

with compile_ahead(workers=6, depth=3) as pool:
    plan = rtx.tune_transformer_block(*args, **kwargs)
print(pool.stats, pool.errors)
```

## Scheduling

* A worker starts a fresh interpreter with CUDA devices hidden. It gets the owner's architecture, GPU UUID and SM count and checks compiler flags, source and runtime fingerprints. It builds static objects with fake tensors. Processes share the existing locked, checksummed, atomic object store.
* The caller keeps the GPU and the original tuner. Only the ordinary evaluator checks outputs, gradients and timing, records evidence and chooses winners. A failed export can still compile inside the evaluator. No numerical or winner thresholds change.
* Depth counts the current candidate. The opening can look ahead through legal unseen coverage proposals within the remaining trial count. With speculation disabled, adaptive candidates wait for selection. The admission timer includes exposed wait. An early stop can leave unused work. The same time budget can admit a different number of trials.
* The sparse block preflight starts a missing expert seed while attention is being selected. The pool deduplicates identical factory requests across forward, backward and subsequent trials. It cancels queued tasks at scope exit and joins running workers.
* Coverage includes static MXFP8 routed expert factories, flat Sinkhorn, hard selection, quotas and CuTe metadata stages, prepared dense MXFP8 forward and decomposed dense backward GEMMs. Dynamic-capacity plans, attention compilation, Inductor tracing, hard-routing graphs and the remaining factories stay on the ordinary path.

## Adaptive search on HOME RTX 5090s

The opt-in pool can now export the next likely CuTe objects while the GPU owner checks and times the current trial. To try it without a trained model, run the same tuning call inside the following scope.

```python
with compile_ahead(workers="auto", depth=5, speculate=True) as pool:
    plan = rtx.tune_transformer_block(*args, **kwargs)
print(pool.stats, pool.errors)
```

* The CPU workers stay alive across searches in one scope. Dense and sparse block preflight can enqueue a missing FFN seed while attention tunes. The expert tuner starts its expensive ping-pong challenger during portfolio construction when depth permits.
* For the supported built-in arms, the owner copies bandit statistics, exclusions and RNG state. It predicts alternative next proposals assuming the incumbent holds. No forecast creates an observation. The actual scheduler runs again after measurement. Its choices still depend on elapsed cost and timing eligibility.
* Each previously unseen export gets credit from every predicted candidate that needs it. Priority uses observed next-trial reuse by family, arm and forecast rank, an optional nonnegative benefit estimate from `advisor(context, config)`, and the predicted cost of missing objects. The queue allows up to three outstanding guesses. Required jobs overtake queued guesses. Running compilers finish normally.
* Automatic concurrency uses CPU affinity, available cgroup quota, system load, outstanding work, elapsed budget and unused forecasts. It adjusts the active limit among 4, 6, 8 and 12 with lower caps for small machines. An explicit integer fixes the limit. An object cache hit in the owner is stronger evidence than a completed worker export.
* Cache keys ignore Python object sharing across subprocess serialization. Source, device, ABI, build options and schedule values remain part of the identity. The new key format incurs one cold rebuild.

### Matched cold searches

Each search used fresh CuTe, Inductor, Triton and CUDA cache directories. Both sides used seed 19381, the same shape, trial count, board, a 100 s ceiling and the ordinary Inductor evaluator. Wall time includes pool startup, the search, paired promotion and teardown. Fixture construction precedes the timer. The previous implementation used six workers and depth three. The updated arm used automatic concurrency, depth five and the frozen rank and mutation models for export priority only. The four cases were development workloads and each wall is a single run. This comparison measures time to complete a fixed number of trials. Adaptive configurations can diverge.

| Training workload, 6,144 tokens | Trials | Previous | Updated | Time saved | Previous / updated winner latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense 768 → 2,304, recompute | 24 | 37.13 s | 17.50 s | 52.9% | 1.007× |
| Dense 512 → 1,792, saved MXFP8 | 8 | 23.85 s | 10.35 s | 56.6% | Same config |
| Experts 512 → 256, E96 K8 | 24 | 24.79 s | 19.07 s | 23.1% | 0.990× |
| Flat routing E96 K8, five Sinkhorn iterations | 8 | 24.27 s | 23.60 s | 2.8% | 0.995× |
| Total | 64 | 110.04 s | 70.52 s | 35.9% | |

All 64 updated trials passed evaluator checks. The three distinct winners were remeasured with the production evaluator using ABBABAAB, BAABABBA, BAABABBA and ABBABAAB, with four seconds between groups. All 96 observations were timing-eligible. None cleared the 1.5% practical threshold in either direction. The expert winner was about 1% slower in every group. Routing saw little improvement despite 59 owner hits and one owner build in the audited cache.

Of 67 predicted jobs, 54 were eventually required and 48 were ready when needed. There were 13 unused jobs in 207 submissions. The combined time inside compiler preparation fell from 22.27 s to 15.08 s. Most dense savings occurred inside the evaluator. In a diagnostic trace, 12 worker and owner signatures had equal printed values, yet only three generated matching keys. Correcting that mismatch and covering missing backward quantizers avoided repeated builds.

### Controls and limits

| 24 trials | Previous | New cache and factory coverage, old scheduling | Adaptive without models | Adaptive with models |
| --- | ---: | ---: | ---: | ---: |
| Dense recompute | 37.13 s | 22.35 s | 17.43 s | 17.50 s |
| Experts | 24.79 s | 24.78 s | 16.85 s | 19.07 s |

There is no measured case for requiring learned priorities. The model-free expert search submitted 68 jobs versus 84 with the advisor. The two searches evaluated different candidates. On the model-free expert replay the previous / updated latency ratio was 1.003×. The model-free dense run chose the same winner as the learned arm. Use model-free scheduling first. On an earlier direct-screen dense build, 4, 6, 8 and 12 workers took 14.09, 14.27, 14.37 and 14.49 s. All picked the same configuration. That sweep tests concurrency only.

A fast warmup gave two competitive dense candidates stable short probes followed by more than 3% drift between rounds. This steered the early build to a 7.4% slower winner. Speculative dense searches now complete a full warmup after a short probe survives screening. Rejection and promotion thresholds stay unchanged.

For research, `benchmarks.search_holdout` accepts `--workers auto --depth 5 --preview basic` or `--preview learned` with the trained artifacts in the cohort root. The optional `--direct-screens` flag captures candidate MXFP8 MLP graphs directly in an in-memory benchmark. It retains full Inductor execution for the initial anchor and paired finalists, separates the prepared graphs and excludes direct captures from the promotion cache. It recovered the original dense recompute winner in 15.60 s. Keep it experimental.

[Per-case counters and replay ratios](compile_ahead_adaptive.json) accompany this report. Local trial records and four-group replays are under `autotune_logs/compile-1223-fJDWiP5E/`. The cases use `benchmarks.acquisition_cohort.case_for` with entries 0, 2, 1 and 1 from the second acquisition plan in table order. The first case ran on GPU 0 and the other three on GPU 1.

## Earlier CPU measurements

Seven expert training configurations from the local interaction panel generated 112 distinct export jobs. Each run started with an empty object directory. Two runs per worker count used order 1, 2, 3, 4, 6 and its reverse. Times below average the two walls including worker startup and teardown, with one barrier per shape. Each run completed all 112 exports. This measures compilation only. No GPU timings or numerical checks enter this table.

| Workers | Seconds | Objects/s | Relative to one worker |
| ---: | ---: | ---: | ---: |
| 1 | 40.01 | 2.80 | 1.00× |
| 2 | 21.73 | 5.15 | 1.84× |
| 3 | 16.53 | 6.78 | 2.42× |
| 4 | 14.55 | 7.70 | 2.75× |
| 6 | 13.02 | 8.60 | 3.07× |

## Reproduction

Use a local reverse-ablation cases file. The benchmark writes a new report on the current source and leaves the discovery and verification journals alone. Run each arm in a fresh interpreter. Use the same GPU, seed, case indices and Inductor cache state across arms.

```bash
CUDA_VISIBLE_DEVICES='' python -m benchmarks.compile_ahead "$CASES" --cpu --workers 6 --output cpu6.json
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compile_ahead "$CASES" --workers 0 --indices 4 10 --output serial.json
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compile_ahead "$CASES" --workers 6 --indices 4 10 --output six.json
```

The GPU commands replay fixed factorial candidates. Add `--search balanced` or `--search thorough` to exercise the corresponding search policy. Add `--uncached` to a zero-worker arm to disable the object store. Compare candidate identities, eligibility, errors and selected latency alongside wall time. A submitted job counts as used when its candidate requests it. Check the owner's object hits separately to verify effective reuse.

## Earlier RTX 5090 results

The fixed panel used four legal configurations per workload, in the same order, with seed 19381, fresh processes and cold object stores. Both arms had warmed Inductor caches. The six-worker arm ran first at depth three. Search wall includes compilation, numerical validation and timing. It excludes the fixture, which can itself build a router. This panel was measured before extending export to legacy grouped experts. See the [recorded results](compile_ahead_results.json) for source fingerprints and individual timings.

| Training workload | Serial export | Six workers | Search speedup |
| --- | ---: | ---: | ---: |
| 4,096 tokens, D2048, 32 experts, top-6, H256 | 6.61 s | 3.21 s | 2.06× |
| 8,192 tokens, D512, 64 experts, top-4, H128 | 7.08 s | 2.94 s | 2.40× |
| 2,048 tokens, D512, dense H2048 | 11.89 s | 7.49 s | 1.59× |
| 12,288 tokens, 16 experts, top-2 routing | 13.61 s | 8.97 s | 1.52× |
| Combined search | 39.19 s | 22.61 s | 1.73× |
| Including setup and shutdown | 47.34 s | 31.27 s | 1.51× |

All 16 candidates passed and had identical reported maximum errors in both arms. Three workloads picked the same winner. The dense MLP picked a different schedule. Its top two were 212.99 and 213.28 µs in the parallel run, while the serial winner measured 208.73 µs. This single panel does not establish a sub-0.5% winner regression bound. Nine dense objects still compiled on the owner. Inductor, graph construction and validation also remain serial.

### Budgeted expert search

The 4,096-token model also ran the normal search policies with the same seed and fixture on the extended implementation. Here the serial arm used the ordinary uncached compiler. The parallel arm used six workers and depth three. The search policy can change later proposals based on measured costs. The total includes fixture creation, search and worker shutdown.

| Balanced | Serial | Parallel |
| --- | ---: | ---: |
| Candidates evaluated | 4 | 16 |
| Search wall | 24.69 s | 23.33 s |
| Total wall | 28.18 s | 28.63 s |
| Selected trial median | 1.771 ms | 1.775 ms |

The first four candidate IDs and maximum errors matched. All 16 parallel trials passed. The owner loaded 66 objects, with no missed builds in the tracked factories. The increased coverage came at approximately equal startup cost. These figures measure the search experience. They do not imply a training throughput improvement.

For a complete sparse block with packed inputs, run the following command with an empty output directory.

```bash
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.preflight_budget moe512 ./cold-block quick --compile-workers 6 --compile-depth 3 --ready
```

This packed block took 36.93 seconds through preflight including worker shutdown. It submitted 69 distinct factory jobs, exported 84 objects and left 5 jobs unused (7.2%). One job can produce several objects. Two graph replays with changed inputs and upstream gradients produced finite output and gradient norms. This is a smoke test without a matched serial block baseline.

### Thorough search and winner checks

Both thorough searches finished all 32 trials. The six-worker arm ran first. It took 39.53 seconds in search and 44.76 seconds total, versus 51.40 and 54.90 seconds for serial. The total speedup was 1.23×. Six workers exported 104 objects. The owner reported 104 hits and one build. All 16 shared candidates had matching maximum errors. The two search paths diverged after the early trials. Faster preparation changes observed trial cost, which is an input to the bandit. Timing noise can also change the next parent.

The initial winning medians were 1.742 ms serial and 1.763 ms parallel. To compare selected schedules under the same conditions, I reconstructed the proposals from the recorded IDs and observations, checked both winners against their full configuration IDs, and ran both in one process with the same fixture and the ordinary evaluator. I used the same procedure for the dense pair in the fixed panel. In the recorded rechecks, A is the serial winner and B is the parallel winner. The sequence was `ABBABAAB`, `BAABABBA`, `BAABABBA`, `ABBABAAB` with four seconds between groups. Each group reports median B latency divided by median A latency.

The median of the four group ratios was 1.0129 for thorough MoE and 0.9971 for dense MLP. The dense difference did not persist. The thorough loss persisted in every group (1.18–1.35%). The serial winner used packed expert weight gradients and the parallel winner used persistent weight gradients. Several other schedule fields changed too, so these measurements cannot attribute the difference to one field. Keep compilation opt-in. The next experiment should separate the cost used to rank search strategies from the time spent waiting on prefetched work, while continuing to enforce the real elapsed-time budget.
