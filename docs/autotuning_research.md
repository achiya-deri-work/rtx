# Fast first-hit autotuning for RTX

Review of [85452cb](https://github.com/achiya-deri-work/rtx/commit/85452cb7d7da51d34293c8e9a0844c5f64b1a441) · 22 December 2026 · [Local measurements and replay records](autotuning_research_5090.json)

**Search thousands of cheap descriptions and build very few executables.** A small model looks affordable for the first job. It can only influence the second job if it ranks candidates before they enter a compiler. Keep direct measurement of the incumbent and challengers. Measure success by time to a good, reusable training plan, including the long tail of bad decisions.

The first two changes I would test are lazy traversal of existing candidates and reuse of compiled artifacts. Then test whether a learned challenger can displace a hand-chosen one at equal wall time. The strongest evidence for the first two comes from current RTX traces. The evidence for the third is mixed.

This review leaves runtime code, numerical policies and defaults unchanged.

## 1. What actually costs time

### Two new first-hit probes

I timed [the benchmark's prepare function](../benchmarks/model_autotune.py) in new processes on two idle RTX 5090s, with Torch 2.15.0+cu132, Triton 3.9.0 and CuTe DSL 4.9.0. Quick, MXFP8, BF16 dW disabled, two finalist rounds. Each preparation constructs one training block, tunes the requested families, runs forward and backward, checks finiteness and synchronizes. It excludes process imports, compilation of the user's entire model and optimizer steps.

| Seconds unless marked | Dense512, GPU 0 | Packed moe512-skew, GPU 1 |
|---|---:|---:|
| Tokens, width, attention | 2,048 × 512, bidi MHA64 | 4,096 × 512, bidi MHA64 |
| First preparation, run A | 25.45 | 52.12 |
| First preparation, run B | 24.89 | 52.18 |
| CuTe explicit compile calls in B | 45 | 112 |
| Time inside those calls | 14.60 | 18.00 |
| CuTe preprocessing hook | 0.63 | 0.82 |
| CuTe original IR generation | 5.62 | 3.55 |
| CuTe backend | 8.62 | 13.82 |
| Of which compiler pass entry | 6.92 | 9.28 |
| Triton compile entry | 2.75 | 9.13 |
| Dynamo frame compile entry | 0.75 | 1.67 |
| Union of CuTe, Triton and Dynamo entries in B | **18.10 (72.7%)** | **28.24 (54.1%)** |
| Outside those three entries | 6.79 | 23.93 |
| Fresh process with all A winners loaded | **5.56** | **12.37** |
| CuTe calls after winner reload | 22 | 64 |
| Time in CuTe after winner reload | **4.15** | **9.67** |

**Parsing is a small part of the observed cost.** The CuTe preprocessing hook took 2.5% and 1.6% of cold preparation. It includes checks and transformations, so these figures do not isolate parsing. Generating lower-level IR and running the backend are much larger. This favors descriptors that can be scored without tracing the candidate. It says little about the incremental cost of reading metadata that a compiler has already generated.

**Reload still builds executable code.** About 75% and 78% of measured fresh-process preparation with winners already present was spent inside CuTe. A perfect ordering model that produces the same winners cannot remove that work by ordering alone. Persisting a winning schedule and persisting its executable address different costs. The difference between cold and reload also includes changed cache conditions, validation and search setup. It is not a measure of wasted compilations.

**The sparse remainder warrants its own trace.** In B the MoE process spent 2.42 s inside the shared CUDA batch sampling helper, 1.23 s in the graph warmup helper and 0.029 s entering 63 graph contexts. Those hooks have partial coverage. In particular, graph entry excludes the captured body, and attention has separate measurement logic. Do not assign the remaining 23.93 s to Python, parsing, GPU idle time or a single compiler. The next trace should include candidate preparation outside the evaluator, validation, final confirmations, attention timing, Triton JIT below the public wrapper, device waits, and time spent writing evidence.

#### How to interpret the measurements

- I used Python 3.13 local `sys.monitoring` start/return callbacks without replacing compiler functions. Each row is the union of intervals for that function clipped to `prepare`. Rows overlap. Only the combined row merges the three top-level entries. These are inclusive wall times, including work they invoke and any waits. They are neither GPU durations nor separate additive compiler phases.
- The common hooks were `CompileCallable.__call__` for `cute.compile`, `BaseDSL._preprocess_and_replace_code`, `BaseDSL.generate_original_ir`, `CompilerBackend.compile`, `Compiler.compile` and `torch._dynamo.convert_frame._compile`. B added `triton.compile`, garbage collection, CUDA graph entry, synchronization, cache emptying and two measurement helpers. The JSON combined field in A and reload omits Triton. Use B for combined coverage. Entry counts can include cache lookups.
- A and B used separate new RTX, Inductor, Triton, CuTe and CUDA cache directories, one Inductor compile thread and seed 810. Reload used A's directories with [the strict warm helper](../benchmarks/model_autotune.py), which rejects missing winners. Dense reloaded 4 attention and 2 MLP trials. MoE reloaded 4 attention, 2 affinity, 2 routing, 2 expert and 3 shared MLP trials. These are family trial counts, not binary counts. A host can still have warm system caches. The two GPUs did different work. No GPU-to-GPU performance comparison follows.
- To repeat the boundary, run [cold](../benchmarks/tuning_regression.py) for `panel(0)["dense512"]` or `panel(0)["moe512-skew"]` with Quick, then call `model_autotune.warm` in a fresh process with the recorded cache path and policy on a new CUDA stream. The regular regression command records overall cold time, without these additional monitoring hooks. The probes are diagnostics, not qualification of any proposed change.

### The CPU can also spend seconds returning one suggestion

The [orchestrator](../rtx/autotune/orchestrator.py) asks for **one** proposal. [CoordinateLocalSearch](../rtx/autotune/strategies.py) first turns the whole neighborhood into a list, even when shuffling is off. [DiscreteKernelAdapter.neighbors](../rtx/autotune/core.py) constructs updated configs and computes normalized IDs before yielding. The [MLP adapter](../rtx/autotune/mlp.py) spans forward, recomputation, activation transport, dX and dW choices. A large fraction of those objects never reach a timing call.

I replayed all 17 Thorough MLP local proposals in the three [existing P5 cases](tuning_regression.md) on CPU. I used each recorded parent, earlier IDs and the real update, identity and rejection functions on meta tensors, with a 170-SM profile. The test compares materializing the iterator and stopping at the first unseen legal result against streaming it to that same result. Order alternated by trial-index parity.

| Parent replay | Decisions | Original logged local proposal time | Rebuilt lists | Streamed | Same next ID |
|---|---:|---:|---:|---:|---:|
| dense512 | 5 | 11.22 s | 11.04 s | 2.38 s | 5/5 |
| dense512 rotated pack | 5 | 11.52 s | 10.91 s | 2.37 s | 5/5 |
| moe512-skew shared MLP | 7 | 15.72 s | 15.06 s | 0.82 s | 7/7 |
| Total | 17 | 38.47 s | **37.01 s** | **5.57 s** | **17/17** |

The lists held 60,440 yielded neighbors in total. The searches needed 1,528 yielded entries. Some dense proposals still took 0.4 s to return the first item because inactive or duplicate updates occur before a yield. Compare lazy enumeration, cached per-parent prefixes and skipping provably inactive axes before updating a full configuration. Preserve ordered deduplication, shuffled behavior and deterministic resume.

The **6.6×** applies to the isolated traversal. This replay fixed the parent, omitted the bandit and did not time a GPU. Under a deadline, a faster proposer might admit more trials and choose a different plan. Quick never reached this adaptive local arm in the three recorded cases. Its main cost lies elsewhere.

### Is a tiny model fast enough?

One CPU microbenchmark on a Ryzen 9 9900X, NumPy 2.5.5, one BLAS thread. Median after a warmup. The first two rows use the same 128 preconstructed neighbors of the dense512 initial MLP. The other rows use random, contiguous FP32 arrays, a bias-free 64 → 64 → 32 → 1 MLP, two ReLUs and an unordered top-eight partition.

| Operation | Median |
|---|---:|
| Full adapter features for 128 configs, 948 fields in first row | 201.75 ms |
| Geometry helper alone for 128 configs | 3.29 ms |
| Synthetic scoring of 128 ready rows | 0.015 ms |
| Synthetic scoring of 4,096 ready rows | 0.349 ms |
| Synthetic scoring of 65,536 ready rows | 7.30 ms |

Five measured feature passes and 31 scoring passes per size. Geometry is a subset of the full features. No legality, feature extraction, model loading or data conversion is included in scoring. The inputs and weights are synthetic. **There is no prediction-quality result here.** The useful conclusion is that a compact, batched representation deserves a trial. Calling the generic feature exporter thousands of times would defeat much of the purpose.

## 2. How much search is useful today?

[Named efforts](../rtx/autotune/effort.py) set 8/16/32/64 cumulative trials and 15/30/90/180 soft seconds respectively. They are applied per tuning context. Quick can run many family searches on one block and still see only two trials for a particular family. A learned strategy that begins at trial 5 can have zero impact on first use.

| Existing regression panel | Quick cold | Balanced cold | Thorough cold | Quick / Balanced / Thorough throughput relative to off |
|---|---:|---:|---:|---|
| dense512 | 23 s | 33 s | 66 s | 1.114× / 1.090× / 1.116× |
| dense512 rotated | 25 s | 39 s | 70 s | 1.118× / 1.120× / 1.124× |
| moe512 skew | 44 s | 88 s | 183 s | 2.489× / 2.476× / 2.328× |

These are the earlier benchmark's separate comparisons with off, including compiled forward and backward and excluding the optimizer. Compiler caches could be populated. Use the direct comparisons for close decisions. The dense512 Balanced gap estimated at 2.42% fell to 0.32% directly. Packed MoE Thorough had **7.77% higher latency than Quick**, repeated at 7.80%. Attention and affinity agreed. The route, experts and shared MLP changed together. No single component has been identified as the cause.

Summing observation records from the same three runs, Quick logged 2, 2 and 9 non-attention trials. Their `compile_ms` fields amount to 11.39/12.23, 11.64/12.50 and 20.94/22.81 seconds of evaluator time. The [MLP](../rtx/autotune/mlp.py) includes initial execution and numerical comparison. [Routing](../rtx/autotune/routing.py) includes warmup and capture. These fields cannot measure compiler-only cost. The JSON reports sessions, observations, proposals and the nested setup field separately.

There is evidence for spending effort on the *right* choice. [Compiled block refinement](transformer_autotuning.md) with additional saved-state memory reached 1.051× on dense512 and 1.118× on dense1024. The two larger MoEs kept their plans. A seemingly faster dense fusion failed stacked gradient checks. Preserve the memory budget, full-block comparison and independent numerical checks when changing search.

## 3. What compilers and libraries do

### Inductor has several independent decisions

I checked the installed Torch 2.15 files in addition to upstream descriptions. A backend being available does not imply that ordinary `torch.compile` enabled its maximum search. The user's outer graph and RTX's private tuning evaluations have different boundaries.

1. **Choose which implementations to admit.** ATen, Triton, and optional template backends can compete when enabled and compatible. For NVGEMM, PyTorch describes enumerating compatible CUTLASS operators, ranking them with NVIDIA's analytic model, then compiling only a few. The [PyTorch article](https://pytorch.org/blog/gemms-torchinductor-cutedsl-backend/) describes a five-candidate default and B200 results. The installed [Torch 2.15 configuration](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/_inductor/config.py) has a default cap of ten per family and a separate opt-in for supplementary configurations. Its comments identify medium-M BF16 misses at shallower caps. The listed default GEMM backends here are ATen, Triton and CPP. Import the strategy, not the B200 cap or performance numbers.
2. **Use learned filtering where there is evidence.** The [MM lowering](https://github.com/pytorch/pytorch/blob/main/torch/_inductor/kernel/mm.py) can request ten AutoHeuristic choices and retain the external MM control. Collection mode leaves the choices intact. The [heuristic interface](https://github.com/pytorch/pytorch/tree/main/torch/_inductor/autoheuristic) also has confidence-based abstention for single decisions. Ranking, guaranteed inclusion and returning no opinion are distinct capabilities. A training corpus collected only after learned filtering would omit most evidence of its mistakes.
3. **Share compilation across runtime variants.** The CUTLASS path in [AlgorithmSelectorCache](https://github.com/pytorch/pytorch/blob/main/torch/_inductor/select_algorithm.py) has a two-pass prescreen. It can hold a runtime setting fixed, screen kernels, then expand runtime options on survivors. It distinguishes a kernel identity from a choice identity including runtime values. It also supports precompilation futures, benchmarking and caching. This is a particularly useful design for multi-kernel RTX plans. Verify the true specialization boundary before grouping two candidates. A CuTe constexpr changes compiled code even if it looks like a launch option.
4. **Delay irreversible choices where fusion matters.** Inductor can retain several Triton alternatives for [epilogue fusion evaluation](https://pytorch.org/blog/gemms-torchinductor-cutedsl-backend/). A slightly slower standalone GEMM can enable a cheaper composed graph. RTX has the same problem across packed layouts, saved state and the backward consumer. Carry a few structurally distinct plans to the compiled block test.
5. **Amortize the outer compiler.** [Regional compilation](https://docs.pytorch.org/tutorials/recipes/regional_compilation.html) exploits repeated layers. [Compile caching](https://docs.pytorch.org/tutorials/recipes/torch_compile_caching_tutorial.html) covers several kinds of artifacts. Neither automatically eliminates explicit compilation inside a custom kernel factory. RTX's MLP evaluator resets a candidate closure's Dynamo code, and block refinement makes a fresh code object per schedule. Reuse must preserve guards and avoid resetting the caller's compiler cache.

The closest lesson for **compiler parsing** is that a compiler already in possession of its graph can cheaply expose shapes, strides, fusion consumers and static metadata. An RTX adapter already knows its shape, strides, transform flags and schedule. Constructing FX, MLIR, PTX or SASS for thousands of speculative variants simply to extract richer features would move the expensive step ahead of pruning. Collect registers, spills, actual shared memory and compiler diagnostics on built candidates for offline supervision or the next decision only.

### Other production designs

| System | How it controls cost | Practical consequence for RTX |
|---|---|---|
| [Triton](https://triton-lang.org/main/python-api/generated/triton.autotune.html) | User configs, explicit tuning key, early pruning, optional performance model and top-k, optional timing persistence. Hooks can restore mutable inputs. | Make pruning cheap and deterministic. Never benchmark a mutating backward with state left over from another candidate. |
| [Helion](https://helionlang.com/api/autotuner.html) | Options include a random-forest classifier for candidates in a good latency quantile, neighborhood mutations, diversity penalties and feedback. Its [heuristic search](https://helionlang.com/_modules/helion/autotuner/heuristic_search.html) starts with seeds and promising individual moves. | This is the closest example to aggressive model-guided traversal. Use offline experience for the first two pulls. Online refitting needs a larger sample than Quick usually provides. |
| [TileLang](https://www.tilelang.com/programming_guides/autotuning.html) | Parallel compilation, validation, benchmarking and cache reuse. | Parallelize a short committed queue where CPU work dominates. Avoid speculative compilation of the whole frontier. |
| [cuBLASLt](https://docs.nvidia.com/cuda/cublas/index.html) and [nvMatmulHeuristics](https://docs.nvidia.com/cuda/nvidia-matmul-heuristics/index.html) | Fast hardware-aware estimates narrow an existing set. Repeated host queries still cost time, so reuse the selected algorithm. | The [CUTLASS Operators wrapper](https://docs.nvidia.com/cutlass/latest/media/docs/operators/api_reference/heuristics.html) documents SM100 models. Do not assume it can rank custom SM120 code. It also cannot see RTX's surrounding packing, saves or backward consumers. |
| [FlashInfer](https://docs.flashinfer.ai/autotuning.html) | Operation and runner signatures, shape buckets and cached tactics, with fallback outside coverage. | Share recommendations across similar packs while retaining actual legality checks. A bucket for search reuse need not be the guard for executing a binary. |
| [OpenXLA](https://openxla.org/xla/persisted_autotuning) | Persist tuning decisions per fusion and reuse matching ones as a model changes. | Incrementally retain unaffected kernels. Keep revision and GPU compatibility explicit. |
| [CuTe DSL](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_general/dsl_jit_caching.html) | Reusable JIT executors and [exportable artifacts](https://docs.nvidia.com/cutlass/4.8.1/media/docs/pythonDSL/cute_dsl_general/dsl_ahead_of_time_compilation.html). | Installed 4.9.0 `cutlass/base_dsl/compiler.py`, `CompileCallable._compile`, sets `no_cache=True` for explicit compilation. See also [CUTLASS issue 3398](https://github.com/NVIDIA/cutlass/issues/3398). The implicit file cache alone cannot be assumed to cover this path. Test export and load on the exact ABI. |

### What the research adds

| Approach | Useful insight | Where I would apply it |
|---|---|---|
| [AutoTVM](https://arxiv.org/abs/1805.08166), [Ansor](https://www.usenix.org/conference/osdi20/presentation/zheng), [MetaSchedule](https://arxiv.org/abs/2205.13603) | Transfer a learned ranking across workloads. Separate structural choices from their numerical parameters. Sample, evolve and allocate trials across tasks. | Represent a legal family first, then its tile and pipeline decisions. Use evolutionary search for offline discovery and spend marginal trials where they matter to the whole block. |
| [Halide GPU autoscheduler](https://arxiv.org/abs/2012.07145) | Freeze relatively unimportant parts, group structurally similar decisions and sample hierarchically. | Branch on expert dW strategy or activation storage early. Leave small vector and store variations until a family survives. Keep an occasional counterexample probe to test this simplification. |
| [ROLLER](https://www.usenix.org/conference/osdi22/presentation/zhu), [tritonBLAS](https://arxiv.org/abs/2512.04226), [WaveTune](https://arxiv.org/abs/2604.10187) | Hardware-compatible tilings, memory hierarchy, reuse and discrete waves can constrain search cheaply. WaveTune combines wave-aware sampling with a compact fitted model. | Start with analytical features, especially near occupancy or wave boundaries. Learn the residual where SM120 schedule and compiler effects defeat a simple model. These are hypotheses for RTX training, not reproduced speedups. |
| [DietCode](https://proceedings.mlsys.org/paper_files/paper/2022/file/f89b79c9a28d4cae22ef9e557d9fa191-Paper.pdf) | Reuse a shape-generic microkernel search space and account for shape-dependent execution separately. | Separate reusable tile quality from padding, grid tails and sequence distribution. |
| [Kernel Tuner BO](https://arxiv.org/abs/2111.14991), [cost-aware Bayesian optimization](https://arxiv.org/abs/2003.10870) | Observations have unequal cost. Favor cheap information early, while allowing expensive high-upside choices later. | Good controls for offline tuning. On Quick, a new per-shape surrogate has very few observations before the next expensive decision. |
| [TenSet](https://openreview.net/pdf?id=aIfp8kLuvc9), [TLP](https://arxiv.org/abs/2211.03578), [TpuGraphs](https://arxiv.org/abs/2308.13490) | Large measured datasets, sequence representations and graph-level ranking address different prediction tasks. | Collect comparable within-shape candidate sets. Consider a graph model only if a compact block description demonstrably misses interaction effects. TPU performance labels have no direct SM120 meaning. |
| [LLVM MLGO](https://www.llvm.org/docs/MLGO.html) | Separate the compiler's decision interface, logging, training and deployment. | Keep an explicit feature version, a cheap deployed scorer and an ordinary fallback. A training framework need not become a runtime dependency. |

The important split is between **searching an existing kernel family** and **synthesizing new programs**. RTX usually knows the computation and owns a small number of implementations. An optimizer that invents new code can uncover missing families offline. Its compile and correctness costs make it a poor default for a user's first training step.

## 4. RTX already has much of the machinery

- The [generic framework](../rtx/autotune/README.md) includes conditional spaces, candidate sampling, cost models, bandits, ask/tell sessions, worker orchestration and trial journals. [Named effort](../rtx/autotune/effort.py) uses progressive openings, local and random moves and family-specific proposals. The optional artifact paths default to absent. The online generic cost-model branch guarded by `not progressive` does not automatically run on named Thorough. A class present in the framework is not evidence of a live policy.
- [FrozenPrior](../rtx/autotune/prior.py) already mixes retrieval, latency ranking, feasibility, preparation penalties and diversity. [Portable predictors](../rtx/_portable_predictor.py) support residual trees and a small MLP. [Export tests](portable_predictor_validation.md) preserved the top eight in 482/482 contexts per head. This verifies serialization, not model accuracy. The challenge is producing a better shortlist in time for the first decisions.
- [Attention](../rtx/autotune/self_attention.py) has its own profile and plan selection. It can take host workload samples. [Scoring](../rtx/autotune/attention_plans.py) weights absolute time by pack frequency, limits per-pack slowdown and checks the individual timing groups. [Core search](../rtx/autotune/attention_core.py) can combine forward and backward gains. Adding a ranker only to the generic orchestrator would miss this path.
- [Block refinement](../rtx/autotune/transformer.py) already compares compiled combinations with a bounded coordinate walk. [Winner storage](../rtx/autotune/winners.py) is separate from raw observations. [Worker compilation overlap](../rtx/autotune/compile_pipeline.py) exists under a GPU lease and does not run inside ordinary application calls. [FA4 artifact caching](../rtx/_fa4/cache_utils.py) is an opt-in example for TVM FFI with export and reload. Its ABI and lifetime assumptions need checking before reuse elsewhere.

### What earlier learning attempts actually showed

| Evidence | Decision for a new experiment |
|---|---|
| [Audited study](autotune_evidence_results.md) retained 116,837 aggregated latency rows from 199,038 observations. Of 153 regressions over 2%, 104 lacked the baseline winner in the recorded pool, two generated it without measuring it, ten measured it but chose something else and 37 were unresolved. | Record separate failures of generation, ranking, admission and final selection. A stronger ranker cannot retrieve an absent candidate. |
| ExtraTrees plus portfolio had 2.94% mean eight-trial regret on a historically held-out 5090 versus 8.51% for random. Yet a fresh 5070 Ti forward shape was 16.21% slower than ordinary search. Its baseline winner ranked 86th of 128. [Details](autotune_evidence_results.md) | Preserve anchor-specific moves independently of learned rankings. Merely reserving a local move can search around the wrong parent. Do not train against random alone. |
| A [separate prospective pilot](predictor_prospective_local_wave1.md) found 1.077× geometric mean kernel throughput relative to the existing policy across seven compatible tasks, at about 1.10 extra seconds per task. One geometry, one seed. | There is upside worth retesting on current kernels and true startup time. Old Torch and CuTe labels are historical evidence. |
| [Routed expert proposals](mxfp8_moe_eight_trial_prior_20261119.md) and [flat router changes](autotune_cycle3_20261120.md) improved results by exposing coupled moves and additional parallelism. [Recent model results](model_autotune.md) put Quick at 97.83–101.53% of Thorough across four tested models. | A model must beat strong structural defaults on unseen cases. Optimize cold latency and the worst misses first. The existing four comparisons leave little demonstrated room for mean throughput improvement. |

## 5. A concrete search design to test

### Three identities for every decision

1. **Execution contract.** Numeric format, pass, gradients, determinism, saved-state permissions, scratch cap, device, dimensions, strides, alignment, masking, source and environment. This controls legality and [winner reuse](first_hit_autotuning.md). Keep saved expert state and BF16 dW permissions independent. Never let a speed score purchase an arithmetic change.
2. **Executable identity.** For each kernel in a plan, record implementation revision, target, compiler and flags, ABI, static extents, dtype/layout assumptions and constexpr values. Distinguish runtime parameters and validate all guards. Two plans can share six binaries while differing in a seventh. Cache successful artifacts under this identity. Reconstruct scratch, host bindings and captured graphs per process. Test invalidation across versions, code changes, layouts and devices.
3. **Search features.** Coarser geometry, device profile and summary statistics help propose promising plans even when an exact winner cannot transfer. A suggestion from another pack or laptop must pass target legality, measurement and accuracy gates.

This makes it possible to charge a candidate only for **new** work. For instance, a plan reusing all binaries but requiring new graph capture still has a setup cost. Conversely a schedule that changes one shared operand convention may invalidate several consumers.

### Represent and traverse the combinatorial space

Use a conditional choice tree. The first branch selects implementation and storage, the next selects compatible schedules, and later branches refine implementation details. Construct a compact integer descriptor for active decisions only. Precompute legal values and derived features once per family and shape. Use a stable active-field key for deduplication. Check parity against the authoritative normalizer before trusting any shortcut.

A proposed first experiment would generate up to **4,096 descriptors**, with a **50 ms host budget** including enumeration, deduplication, features, model load and ranking. These are targets, not measured capabilities. Preserve today’s structural opening. Spread a small beam across materially different implementations, then expand a promising parent by changing several coupled fields together. Restrict expensive object construction and exact validity checks to a short ordered queue, refilling after rejection. Never drop a legal region solely on an uncalibrated estimate. For approximate masks, allow false positives to reach the authoritative gate and audit false negatives offline.

| Family | First choices | Useful precompile features |
|---|---|---|
| Dense GLU / MLP | Gate and down backend pair, packing and recompute plan, allowed saved state, dW strategy | Per-leg M/N/K, tile waste, expected tensor bytes, live saves times depth, reuse of gate/up or gradient operands, split reduction traffic |
| Expert MLP | Physical capacity, grouped execution, persistent versus split dW, activation and route-gradient layout | Rows per expert and grouped CTA counts, tiles per expert, expert waves, padding, combine traffic, shared branch width and workspace |
| Routing | Row and column reduction mapping, number of shards, transport, repair variant | Local group size, tokens per shard, experts and top-k, reduction passes, expected repair work from representative fixtures. Preserve exact balance and routing semantics. |
| Attention | Mask, head grouping, tile pair, dQ scratch strategy, projection packing | Per-head useful work, tiles visited, partially full tiles, heads per KV head, number of parallel query blocks, bytes per pass and reduction traffic |
| Compiler options | A small set of backend options proven compatible with that implementation | Predicted register pressure, stage footprint, static unroll and previous build time for related artifacts. Measure code size, spills and occupancy only after building. |

For example, approximate final-wave efficiency with `C / (ceil(C / S) × S)` for C independent CTAs and S estimated resident CTA slots. Model several plausible residency levels when registers are unknown. A persistent grid, unequal CTA lengths, split reductions or a nonuniform causal tail can break this proxy. Estimate bandwidth and arithmetic lower bounds per stage, then learn where the proxy fails. Do not hard-reject on the proxy.

**Variable length.** For self-attention, useful query-key pairs per head are `Σ Lᵢ²` for bidirectional and `Σ Lᵢ(Lᵢ+1)/2` for ordinary causal attention. For unmasked cross-attention use `Σ Qᵢ Kᵢ`. Estimate issued tiles for each candidate, counting the actual traversed mask, rounding at segment boundaries, and separating partial tiles. Same total tokens does not imply the same compute or tail. Use existing host pack metadata at calibration time. Never add a GPU-to-host read of offsets inside the compiled call. Retain observed pack frequencies and deliberately check the long-tail pack. If host metadata is unavailable, use the current safe geometry-based fallback.

### Tiny model tournament

| Candidate | Why include it | Primary failure mode |
|---|---|---|
| Current opening and analytical rules | Mandatory control. Can win on shapes with known structural transitions. | Misses a new implementation or compiler effect. |
| Nearest compatible portfolio with local moves | Cheap cross-shape reuse and transparent behavior. | Nearby dimensions can straddle different tile or wave thresholds. |
| Shallow boosted or randomized trees | Strong baseline on categorical choices and discontinuities. Export to flat arrays. | Poor extrapolation, or high Python traversal cost with large ensembles. |
| Small shared MLP with family-specific outputs | Batched CPU inference and compact residuals over analytical features. | Overconfidence outside the training region and failure to model discontinuities. |
| Quantile classifier plus diverse neighbors | Helion-style alternative when ranking near ties is unstable. | Predicts membership in the fast set but may spend too many slots on near-duplicates. |

Train offline on **within-context** comparisons. A useful target is the log latency ratio to a stable measured anchor. Downweight differences below the measured noise floor. Compare pairwise ranking with regression on that ratio. Score each of N candidates once and compare scalar scores, avoiding inference on all N² pairs. For training, sample pairs around the promotion margin and include strong losers as well as winners. Normalize per task so contexts with many trials cannot dominate.

Fit feasibility and incremental setup cost separately. Compilation failures and deterministic correctness exclusions are different from noisy timeouts. Treat censored outcomes as such. Build features from information available at proposal time, excluding eventual winner IDs, final ranks, timings from future trials and postcompile diagnostics of unbuilt candidates. Detect out-of-distribution cases by support, held-out calibration and disagreement. A confident-looking softmax alone is not a safety check.

Try a protected incumbent, the strongest existing alternate, then one high-value learned challenger and one diverse challenger **as time allows**. If Quick can afford only two physical trials, a protected pair leaves no new slot. In that regime, reduce setup cost first or explicitly compare a replacement second slot in a separate randomized experiment. Do not claim that an unused predictor improved Quick. A cheap model can retain an ordered queue and rescore it on new information without fitting an entire model in the user's process.

### Allocate time at block level

A useful decision rule for the next challenger is

```text
expected benefit in seconds =
    expected remaining compatible calls
    × probability of a usable result
    × expected positive latency saving per call given usability
    − expected additional critical-path setup seconds
```

Condition savings on the full consumer path and the actual pack mix. Include compilation, verification and any new graph capture. Count each shared artifact once. Reserve time for final confirmation. An isolated family speedup is an imperfect proxy for block gain. Use a conservative lower estimate or abstain for unseen families. This is a one-step heuristic, not a proof of optimal search. A small exploration allowance in offline runs helps discover useful choices that only work in combination.

For intuition, spending an extra 10 seconds to save 4 μs per repeated block takes 2.5 million block calls to repay. With eight identical layers using one plan, that is 312,500 training steps at one use per layer per step. Saving 100 μs instead takes 12,500 steps. Reuse across future jobs only counts if the winner and required artifacts remain valid. Show this break-even when the run length is unknown.

The existing [admission estimator](../rtx/autotune/orchestrator.py) extrapolates recent candidate times and reserves confirmation time within a family. Extend the idea across a repeated block in explicit preflight. The layer API cannot infer the user's run length, future shape frequencies or model depth. Keep first-hit effort predictable without requiring those inputs.

## 6. Order of experiments

| Priority | Test | What would change the decision |
|---|---|---|
| P0 | Make unshuffled local traversal lazy, then cache compatible parent work. Add disjoint stage timings, code identities and a count of newly compiled artifacts. | Reproduce the 17 IDs, then verify ordered sequences under changing parents, rejected and exhausted neighborhoods, shuffle, resume and cache invalidation. Compare fixed-trial and fixed-seconds runs. Measure Quick separately. |
| P1 | Prototype persistent executable reuse on one expensive CuTe family. Compare empty caches, winners only, winners with binaries and same-process graph reuse. | Require exact dispatch, output and gradient checks after fresh-process load, safe fallback on mismatch, and lower total startup including export. Inspect the 23.93 s sparse remainder before adding concurrency. |
| P2 | Diagnose the packed MoE reversal. With attention and affinity held fixed, recombine Quick and Thorough routing, routed experts and shared MLP. | Up to eight legal combinations, starting with the two endpoints and three single swaps. Only expand if the single swaps fail to explain the effect. Measure the compiled block, including backward. Preserve numerical gates and include a Quick control in deeper search. |
| [P3 results](shortlist_study.md) | Compare structural, retrieval, tree, MLP and quantile shortlists over the same frozen descriptor pool and budget. | Require improvement over the best nonlearned control at fixed startup time, or the same quality substantially sooner. If retrieval matches ML, ship retrieval. |
| [P4 results](preflight_budget.md) | Try bounded CPU compilation overlap, partial-plan reuse and a global block budget. | Compare one and two workers, RSS, contention, speculative waste, queue waits and cold p95. Keep GPU timing and correctness checks exclusive. Never launch tuning inside capture. |

### Evaluation that can distinguish a better model from a better experiment

- Keep the five [model families](model_autotune.md), including the 1.006B total / 99.85M active MoE. Use [P5's 13 cases](tuning_regression.md) for final evaluation, including changed token counts, the skewed pack and rotating unseen packs. The earlier P5 pilot covered **3 of 52** device/case pairs. The new probes revisit two of them. Auxiliary training data should cover additional widths, masks, GQA and head dimensions. Hold out whole shape families and a GPU, alongside a chronological split for compiler changes.
- Before collecting more data, partition old observations by contract and revision. Historical runs are adaptively sampled. They can test rankings of observed choices, but cannot tell how an unseen candidate would have performed. Collect a small prospective, common pool containing the current trajectory, structural alternatives, all policy nominees and randomized legal choices. Save generator provenance, rejection reasons and the probability of any randomized inclusion. Freeze model and thresholds before new holdouts.
- Report success at two, four and eight actual builds, time to within 2% of the best directly measured valid plan, mean and tail regret, worst case, wall time, memory and compile count. Define regret as `latency / best observed compatible latency − 1`. Separate absence from the pool, missing the shortlist, failing to reach a candidate in time, noisy selection and block interaction. Thorough is one competitor. Use the fastest confirmed compatible measured candidate as the reference.
- Suggested engineering gate for a faster Quick pilot is at least **25% lower median cold preparation** at matched quality, no material deterioration in cold p95 and no confirmed new block slowdown above 2%. Alternatively require a clear latency or tail improvement under the same startup budget. These are proposed decision thresholds. A few development shapes cannot establish a population p95. Require repeated fresh processes and enough held-out contexts before promotion.
- Screen cheaply. For the finalists, freeze weights, input, upstream gradient, precision, saved-state allowance, software and cache state. Compare `ABBABAAB → BAABABBA → BAABABBA → ABBABAAB` with four-second gaps. Repeat close or reversing cases separately. Measure startup on synchronized host time and steady state with GPU events. Check individual gradients, changed-input replay, stacked execution and device memory. Report standalone block versus optimizer-inclusive step separately.

**Decision.** The near-term opportunity is to remove needless CPU traversal and repeated compilation, and keep a deeper search from discarding a better shallow plan. A tiny model is a credible way to decide which *additional* implementations merit a build. The experiment to justify it is a shorter time to a directly confirmed plan on unseen workloads.
