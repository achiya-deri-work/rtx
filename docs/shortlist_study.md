# Which candidates deserve a build?

P3 tested first-hit search on two RTX 5090s. **Keep the search small.** Two distinct schedules won all 24 training problems for fully packed MXFP8 GEMM. A four-trial search including both was enough on eight further live problems. For dense QK backward, moving the 64-row schedule earlier covered the difficult cases better than a learned ordering.

The [measurement archive](shortlist_study_5090.json.gz) includes the pools, frozen orders, exported ranking models, samples, build identities, held-out results and live comparisons. Torch 2.15.0+cu132, CUDA 13.2, driver 595.112.07, CuTe DSL 4.9.0 extension compiler and Triton 3.9.0. The workloads are isolated kernels with hot operands. The study does not estimate training throughput, performance on laptops, or the cost of producing packed tensors.

## Live fully packed MXFP8 inference

Both operands use row-major scale storage. The output is BF16. Each arm started in a new process with separate empty caches. Times start at the call to the RTX inference tuner after imports and device initialization and end after winner persistence and synchronization. The timer includes candidate preparation, correctness checks and confirmation. Each winner also ran on two fresh operand pairs against a dequantized FP32 reference. The table reports the initial eight shapes with CUDA graph timing. The four-trial Quick control selected exactly the same configurations as eight-trial Quick on all eight.

| Search | Median setup | Sample p95 | Unstable observations | Paired geometric mean vs Quick |
|---|---:|---:|---:|---:|
| Quick, 8 trials | 3.374 s | 3.668 s | 0/64 | 1.000× |
| Quick, 4 trials | 2.295 s | 2.340 s | 0/32 | 1.000× |
| Retrieval, 4 trials | 2.410 s | 2.679 s | 0/32 | 1.695× |

Cutting the budget accounts for the startup savings. Retrieval added 115 ms to the four-trial median and improved steady execution. Compared with eight-trial Quick it saved **28.6%** of median setup. The p95 is descriptive with only eight observations. In a second fresh run, swapping GPUs and reversing the Quick/retrieval order gave 3.428 s and 2.384 s respectively, a 30.5% reduction. Retrieval repeated 8/8 selections and Quick repeated 7/8. The changed Quick case still favored retrieval by 1.97×. The near tie repeated at 1.001×.

| M × N × K | Quick µs | Retrieval µs | Paired speedup |
|---|---:|---:|---:|
| 768 × 256 × 896 | 10.24 | 6.15 | 1.664× |
| 1536 × 512 × 1280 | 12.29 | 12.28 | 1.001× |
| 1536 × 1024 × 896 | 16.40 | 10.24 | 1.602× |
| 3072 × 768 × 896 | 20.47 | 10.24 | 2.000× |
| 4096 × 1280 × 1280 | 47.40 | 24.55 | 1.931× |
| 6144 × 1024 × 1280 | 59.37 | 30.71 | 1.933× |
| 2048 × 1536 × 896 | 30.78 | 16.38 | 1.879× |
| 7168 × 2048 × 1280 | 110.78 | 60.88 | 1.819× |

Fresh paired comparisons used identical packed inputs and the same stream. GPU event groups followed `ABBABAAB → BAABABBA → BAABABBA → ABBABAAB` with four-second gaps. Speedups use the reciprocal of the median within-group latency ratio. The timing columns are separate medians.

**Timing matters.** The original host-timed run rejected 15/128 observations for instability. At 4096 × 1280 × 1280 it rejected a promising ping-pong result, picked a 64 × 64 kernel and achieved only 0.888× Quick on paired replay. The existing graph timing option now reaches fully packed MXFP8 inference. It checks a poisoned-output replay against the validated warmup and measures queued batches using the shared stationarity checks. Graph timings have separate session and winner keys. Graph search keeps the process L2 policy fixed. Host timing remains the default.

## Using the experimental portfolio

The [research prior](../autotune_priors/packed_gemm_5090_retrieval.json) nominates the nearest training winners in log-shape distance. It carries no timings. The adapter rechecks legality, numerics and latency. The two winning schedules were 128 × 128 ping-pong and 64 × 64 interleaved. Both fit in the budget after the initial config and one local neighbor. A fixed pair would provide the same coverage here. The results establish the value of including those schedules. They give little evidence that distance ranking itself helps once both fit.

```python
import rtx

policy = rtx.AutotunePolicy.preset(
    "quick", max_trials=4, initial_neighborhood_trials=1,
    prior_artifact="autotune_priors/packed_gemm_5090_retrieval.json",
    prior_search="retrieval", allow_research_prior=True,
    forward_measurement_mode="cuda_graph",
)
# Warm this shape before application graph capture.
out = rtx.mxfp8_linear(packed_x, packed_w, autotune="balanced", tuning_policy=policy)
```

Here `balanced` enables online tuning and the explicit policy sets the actual effort. For a fresh comparison, pass a separate `autotune_cache_dir` per arm. Only the hot fully packed family with a matching layout seed, kernel revision, RTX 5090, Torch 2.15.0+cu132 and CuTe DSL 4.9.0 extension compiler is eligible. Bounds are M 512–8192, N 256–2048 and K 512–1536, all multiples of 128. Outside this support the prior supplies no donors. The explicit trial cap still applies. A request without research permission rejects the artifact. Public defaults do not load it.

## Frozen comparison

Each family used 24 training and 18 unseen shapes, with the other physical GPU measuring the test split. QK held out head counts 6/12/24 and token counts 2048/6144 across widths 32/64/128. GEMM held out M, N and K. The eight live probes above use a third set of K values. No timing from a held-out shape was used to fit or reorder its candidates.

- Each QK pool used the ten original backward candidates and two uniformly drawn grouped schedules. The benchmark checks sampled input and affine gradients against the FP32 oracle. GEMM used the seed, two neighbors, ping-pong, geometry contrasts and a uniform sample from the remaining legal proposals, 16 in total. Its static control differs from the live adaptive Quick run above.
- The first two candidates were protected for every policy. Nearest-shape retrieval reused compatible schedule IDs. The predictors were 24 randomized depth-six trees, a 32/16-unit ReLU MLP and a randomized tree classifier for top-quartile membership. The regressors target within-shape log latency relative to the initial config. Portable predictions were checked against scikit-learn before freezing orders.
- There were 1,176 actual single-build trials across the two initial pools. Candidate measurement order was randomized. The lowest eligible first-pass median in each prefix determined the winner. A separate reverse pass scored that selection against the best stable second-pass candidate in the measured pool. Each pass used seven calibrated graph batches. Every trial passed its numerical check. All first and second passes were stationary after bounded retries. Repeated Triton build identities across shapes are counted as actual builds with forced cold compilation.
- Wall budgets replay the sum of measured host ranking and complete per-candidate setup times, including validation and first timing. They exclude shared fixture creation, one-time compiler initialization and the reverse pass. These are projections. A candidate that would finish late contributes no usable result. The one-second GEMM structural result has one missing shape. All other cells cover 18 shapes.

Mean excess latency over the best measured candidate, lower is better. The count in parentheses is within 2% at four builds. Host milliseconds include enumeration, JSON load and ranking for these small pools.

| Family | Policy | Host ms | 4 builds | 8 builds | 1 second | 2 seconds |
|---|---|---:|---:|---:|---:|---:|
| QK | Structural | 0.043 | 1.557% (16) | 0.031% | 3.094% | 0.017% |
| QK | Retrieval | 0.074 | 0.496% (17) | 0.043% | 0.544% | 0.043% |
| QK | Trees | 5.214 | 0.476% (17) | 0.042% | 0.515% | 0.042% |
| QK | MLP | 0.781 | 1.386% (16) | 0.042% | 2.003% | 0.042% |
| QK | Quantile | 4.112 | 1.317% (15) | 0.043% | 1.318% | 0.043% |
| GEMM | Structural | 0.871 | 3.237% (16) | 0% | 96.052% (17 scored) | 1.851% |
| GEMM | Retrieval | 0.912 | 0.008% (18) | 0% | 100.954% | 0.008% |
| GEMM | Trees | 5.790 | 0% (18) | 0% | 102.058% | 0% |
| GEMM | MLP | 2.543 | 0% (18) | 0% | 102.058% | 0% |
| GEMM | Quantile | 4.612 | 0% (18) | 0% | 100.975% | 0% |

At two builds every policy gave 3.756% mean excess on QK and 105.299% on GEMM. One second frequently ended before the important GEMM candidate was available. Faster ranking alone cannot repair that budget. No learned policy demonstrated a meaningful advantage over retrieval. The small pools leave open the question of how models perform when ranking thousands of descriptors.

## QK backward follow-up

Retrieval missed a grouped schedule at 6144 × 24 × 64. The original order won that case by about 2–4% in fresh paired runs. After seeing the first results, we tested moving the 16-row baseline behind both the second grouped option and the 64-row baseline. A retrospective replay covered 18/18. We then froze that order for **12 additional shapes**, covering 5/10/20/28 heads at 3072/5120/1536/7168 tokens respectively with each head width.

| Four builds | Within 2% | Mean excess | Worst |
|---|---:|---:|---:|
| Original | 10/12 | 2.975% | 19.875% |
| Retrieval | 11/12 | 0.760% | 9.022% |
| Trees | 10/12 | 1.180% | 9.022% |
| MLP | 11/12 | 0.776% | 9.022% |
| Quantile | 9/12 | 2.360% | 14.048% |
| Revised order | 12/12 | 0.034% | 0.168% |

Through the live four-trial tuner, the two material cases at 5120 × 10 × 64 and 7168 × 28 × 128 improved by **1.197× and 1.114×**. On the latter, two separate captures disagreed enough to exclude the 64-row candidate. The live result used the grouped alternative. Queueing samples did not resolve disagreement across captures, so the QK timing implementation is unchanged. The new order applies to contiguous dense BF16 input and gradient with input and affine gradients, no gain or rounding, RTX 5090, 1024–8192 tokens and 4–32 heads. The first two candidates and full candidate set stay intact. The source fingerprint will cause QK caches to warm again.

## Reproduction

Use separate empty compiler cache directories per phase, set `TRITON_ALWAYS_COMPILE=1` for single-build collection, and expose one idle GPU per process. Use a fresh root for a new study. Install the dev dependencies for offline fitting.

```bash
python -m benchmarks.shortlist_pool ROOT gemm freeze
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.shortlist_pool ROOT gemm train
python -m benchmarks.shortlist_study ROOT gemm freeze
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.shortlist_pool ROOT gemm test
python -m benchmarks.shortlist_study ROOT gemm score
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.shortlist_confirm ROOT gemm structural retrieval 0 1 3
python -m benchmarks.shortlist_runtime ROOT ROOT/prior.json export
```

Repeat the pool and study steps with `qk` and the cards exchanged. Run `python -m benchmarks.shortlist_challenge ROOT` on the QK test GPU for the extra holdout. For live GEMM runs, start a fresh process per arm and index, with forced Triton recompilation disabled. The three arms are `quick`, `four` and `retrieve`. Run indices 0 through 7, rotating arm order. For example, after measuring both arms for index zero, use the verification command below.

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.shortlist_runtime LIVE ROOT/prior.json quick 0 --mode cuda_graph
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.shortlist_runtime LIVE ROOT/prior.json retrieve 0 --mode cuda_graph
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.shortlist_runtime LIVE ROOT/prior.json verify 0
python -m pytest -q tests/test_shortlist_study.py
```

The archive stores each family's JSON records under its name, keyed by filename stem. `runtime.direct` is the original host-timed study, `runtime.graph` the matched graph study and `runtime.repeat` the hardware swap. The CPU test reconstructs both score tables and the training-only prior from those records.
