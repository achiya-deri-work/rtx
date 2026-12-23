# First-hit autotuning on RTX

**P0 reduced cold preparation time by about 17% for dense Thorough and 12% for packed MoE Quick on the RTX 5090.** These are startup measurements for one training block. They do not measure training throughput. [Measurements and fixed-history replay](tuning_startup.json) · [Workloads and qualification protocol](tuning_regression.md)

## What changed

Ordered coordinate search now stops as soon as it has enough legal proposals. Shuffled search still enumerates and shuffles the entire deduplicated neighborhood. For MLPs, the ordered path skips single-axis edits that cannot affect the active schedule. Each adapter remembers up to 512 move IDs and their rejections for each of two recently used parents. Each call checks the current exclusion set again. The cache retains the actual parent because switching a backend can expose previously inactive fields. Replacing the adapter clears its cache.

For runtime MoE search, explicit legal seeds sometimes occupy every slot in the candidate pool. In that case RTX skips generating the discarded random and structural proposals. The audit records `explicit_pool_full`. A progressive expert search with a paired reserve and a full explicit pool estimates the next cold switch using the sum of the two most expensive recent trials out of five. This conservative estimate can admit fewer candidates. It cannot guarantee a deadline.

## Fixed history

Replayed the three recorded Thorough MLP histories on CPU using each prefix of observations, meta tensors, the 170-SM device profile and the real identity and rejection functions. The comparison includes the call to propose one move. All **17/17** decisions matched the journal on parent, coordinate and active configuration ID. The previous full enumeration took 38.76 seconds in total and P0 took 0.152 seconds. This isolates traversal from device timing and adaptive scheduling.

| MLP history | Decisions | Main | P0 |
|---|---:|---:|---:|
| Dense 512 | 5 | 11.494 s | 71.4 ms |
| Dense 512 rotated lengths | 5 | 11.195 s | 72.4 ms |
| Packed MoE shared MLP | 7 | 16.070 s | 8.4 ms |

## Cold preparation and strict reload

Each case used the same physical 5090 for main (`85452cb`) and P0, Torch 2.15.0+cu132, CuTe DSL 4.9 and separate cache directories. Each row covers one main run and two P0 runs. The paired numbers are the two individual readings. The estimates include profiler overhead and ordinary host variation.

| Case | Main cold | P0 cold | Main reload | P0 reload | Builds cold, main → P0 |
|---|---:|---:|---:|---:|---:|
| Dense 512 Thorough | 80.39 s | 65.95 / 66.87 s | 4.41 s | 4.39 / 4.47 s | 130 → 128 / 128 |
| Packed MoE 512 skew Quick | 53.65 s | 47.44 / 47.19 s | 11.55 s | 11.42 / 10.87 s | 224 → 218 / 224 |

- **Fixed trial count.** Dense MLP reached 32 trials in every run. Local proposal time fell from 11.308 seconds for five calls to 0.078 and 0.080 seconds for eight calls. The adaptive paths differed. All dense runs reloaded the same attention and MLP winners.
- **Fixed time budget.** Quick allowed up to eight trials and 15 seconds per family. Neither packed search needed local MLP traversal. Total pool construction across families fell from 9.03 seconds to 3.33 and 2.87 seconds. All 128 expert IDs and their origins matched. The expert winner and both routing winners matched main. The second P0 run chose a different shared MLP after three trials. The first ran two. Both passed paired expert confirmation.
- **Failed intermediate run.** Skipping discarded proposals alone admitted a fourth expert trial costing 8.90 seconds. The expert session took 17.15 seconds and fell back to the incumbent without paired confirmation. The revised estimate preserved the comparison in both P0 runs, which finished the expert session in 7.77 and 7.54 seconds.
- **Numerics.** The benchmark checks finite outputs and gradients in both processes. Separate compiled CUDA Graph checks compare with tuning disabled at matched weights and inputs, then change inputs and upstream gradients and compare replay against fresh execution. See `checks` in the JSON for relative L2 of output, input gradient and combined parameter gradients.

Both laptops ran dense 512 Balanced with fresh-process reload. The RTX 5070 Laptop measured 48.56 / 11.92 seconds cold / reload and the RTX 5060 Laptop measured 66.88 / 16.30 seconds. Each made 63 / 16 builds. These are smoke tests on machines with desktop activity. Neither ran a main control or reached the local search arm.

## Reproduce the trace

Use Python 3.12+ with the project GPU dependencies and one idle GPU visible. Give each invocation a new output directory.

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.profile_tuning_startup autotune_logs/startup-dense --case dense512 --effort thorough
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.profile_tuning_startup autotune_logs/startup-moe --case moe512-skew --effort quick
```

The profiler runs the normal panel preparation and strict winner reload in separate processes. The measured interval is `prepare`, including block creation, tuning or winner resolution, forward, backward and checks. Interpreter launch and imports outside that interval are excluded. The instrumented workers write `cold.json` and `reload.json`. The effort subdirectory also holds the ordinary panel cold record and journals.

- `exclusive_ns` partitions the wall interval across threads. The most recently entered live call gets each overlapping interval. Parent labels include their uninstrumented work and waits. Unbalanced traces fail. Fingerprinting has its own bucket. These timings do not represent GPU kernel durations.
- `build_count` counts completed CuTe compiler pass invocations and Triton compile misses in the traced process. `builds` records the CuTe input bytecode, pipeline and architecture as a digest, or the Triton hash and hit status. A build can yield multiple kernels. These identities are diagnostic and insufficient for executable reuse.
- In the first P0 runs all 16 distinct dense and 51 distinct packed reload build inputs had already appeared during cold preparation. CuTe repeated 16 and 52 pass invocations respectively. This identifies an opportunity to investigate compiler reuse separately. P0 adds no persistent executable cache.
