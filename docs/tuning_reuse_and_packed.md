# Expert executable reuse and packed MoE tuning

For additional static CuTe factories, see the [broader opt-in cache and its measurements](tuning_followup.md). The original expert-only switch below keeps its narrower scope.

The two changes address different costs. Persisting six expert GEMMs shortened repeat startup on an RTX 5090. Timing the shared expert in the same CUDA Graph mode as the training block fixed a ranking reversal on the nine-image pack. [Measurement records](tuning_reuse_and_packed.json) include the individual timing groups, compiler counts, numerical checks and selected IDs.

## P1 · Reuse compiled expert GEMMs

Set `RTX_EXPERT_CUTE_CACHE_DIR` **before warming** to opt in. Use a private, trusted local directory that you control. Files here execute native code. A digest detects accidental damage and cannot authenticate a writer. Keep this directory separate from the tuning journals and winner JSON.

```bash
export RTX_EXPERT_CUTE_CACHE_DIR="$HOME/.cache/rtx/expert-objects"
```

Only statically sized, byte-scale packed expert GEMMs participate. Active-prefix, typed and other factories retain their ordinary path. The in-process factory cache still serves repeated launches. On a factory miss RTX keys the object by the complete specialization, compiler options, source, runtime and compiler fingerprints, device UUID and architecture. Files are locked and staged before replacement. Wrong permissions, missed keys, incompatible objects or failed exports fall back to ordinary compilation. The loader explicitly supplies the static capacity argument that the exported TVM function requires. No user tensor, stream or model state is persisted. This prototype has no disk eviction policy.

### Results

On GPU 0, each row uses a single packed Quick plan across four fresh processes. The controls bracket the two processes using the object directory. All times cover the instrumented preparation interval including the finite forward and backward check. Inductor capture and the 64 subsequent graph replays are separate. Both versions used CuTe DSL 4.9.0 and CUDA 13.2.

| Torch | Empty caches and search | Winners only, before / after | First export | Objects reused | Time saved over export + reload | Replay with objects |
|---|---:|---:|---:|---:|---:|---:|
| 2.15.0 | 47.26 s | 10.96 / 10.82 s | 11.14 s | 9.57 s | 1.07 s | 1.299 ms |
| 2.14.1 | 49.03 s | 11.22 / 11.66 s | 11.46 s | 9.75 s | 1.67 s | 1.032 ms |

The savings compare the sum of the two controls with the sum of export and reuse. Each reused six objects totaling 290,184 bytes. Total builds fell from 52 to 46 and from 58 to 52 respectively. The Torch 2.15 study preceded the shared timing correction and 2.14 followed it. Only compare within a row. The empty-cache runs used the default disabled setting. Enabling export throughout a search can also write losing candidates.

All five family winner IDs matched in each group. With two changed input and gradient seeds, maximum relative L2 across compiled outputs, input gradients, combined parameter gradients and replay checks was below 0.0035%. Damaging one object in a separate copy on 2.15 produced five hits, one invalid entry, one rebuild and one export. The repaired plan passed the same checks.

### What was outside the initial compiler trace?

The earlier [research probe](autotuning_research.md) left 23.93 seconds unattributed. A separate [exclusive trace](tuning_startup.json) of the original packed Quick path measured 9.03 s in candidate pools, 5.37 s in remaining candidate work, 2.42 s sampling, 1.59 s in finalist work, 1.55 s in attention capture, 1.23 s warming graphs and 0.41 s appending journals. These sum to 21.60 s in the new run. The boundaries and runs differ, so this does not reconcile the original residual exactly. The P0 full-pool shortcut already reduced pool work to 2.87–3.33 s. No concurrent compilation was added.

### Reproduce

Use one idle GPU, Python 3.12+ and fresh output directories. The second command reuses the first command's plan and creates a private expert object directory. It also stores temporary reference outputs and gradients in the results directory.

```bash
unset RTX_EXPERT_CUTE_CACHE_DIR
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.profile_tuning_startup autotune_logs/reuse-plan --case moe512-skew --effort quick
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.expert_executable_reuse autotune_logs/reuse-plan autotune_logs/reuse-check
```

## P2 · Why Thorough lost on packed images

On GPU 1 the original [packed comparison](tuning_regression.md) used 4,096 tokens, width 512, bidirectional MHA64, 32 routed experts of width 128, top 4, and a shared MLP of width 256. Routing balances the flattened batch. Attention respects the nine image boundaries. The block uses MXFP8 and disallows BF16 weight-gradient alternatives.

Replaying the original winner files under their exact source fingerprint gave the following changes in full compiled forward + backward latency against Quick. Negative is faster. Attention plan 27 and affinity were fixed throughout.

| Switch from Quick to Thorough | Latency change |
|---|---:|
| Routing only | −1.03% |
| Routed experts only | −0.37% |
| Shared MLP only | +9.75% |
| All three | +8.20% |

Each pair used four interleaved groups of eight samples, eight graph replays per sample and four seconds between groups. The three single swaps explained the direction and approximate magnitude. No two-swap combinations were needed.

### Timing the shared MLP correctly

We remeasured the same two shared MLP configurations on synthetic BF16 operands of the same shapes. Six alternating paired rounds gave the following medians.

| Execution mode | Quick prequant | Thorough on-chip |
|---|---:|---:|
| Direct submissions | 382.7 µs | 357.6 µs |
| Outer CUDA Graph | 86.6 µs | 170.0 µs |

The direct path includes submission overhead and uses a different wrapper for some schedules. The two modes rank the candidates differently. The initial short direct comparison failed the stationarity gate. The table uses a fresh run with 11 samples and eight calls per sample. The mode change and the single swaps identify the error in the benchmark. They do not establish that prequantization always wins.

The model benchmark now passes `shared_measurement_mode="outer_capture"` for MoE, matching the graph replay used for scoring. Library defaults remain unchanged. For a graph-bound application set this option on `BalancedMoE` and warm outside capture. For progressive tuning, use `cache_behavior="refine"` with a compatible previously deployed plan.

The regression panel's optional `--quick-shared-control` copies only the Quick shared winner into each deeper search. It carries no trials or other winners. The runtime uses Quick as the incumbent during deployment qualification. A different winner must clear both the lower-quartile and median paired improvement gates. The panel checks that the session changed and the challenger beat that incumbent. The default panel continues to measure independent searches.

### Matched follow-up on GPU 1

The corrected Torch 2.15.0 panel passed its gate for this workload. The direct Quick versus Thorough comparison went from **8.20% higher latency** in the original replay to **3.58% lower latency** in the new run. Quick measured 1.003 ms and Thorough 0.967 ms in that pair. The four Thorough / Quick latency ratios were 0.9658, 0.9640, 0.9640 and 0.9644. The new routing and routed expert winners also changed, so the direct before/after result includes those changes.

| Effort | Preparation | Shared MLP trials | Throughput vs off | Gap to best latency |
|---|---:|---:|---:|---:|
| Quick | 50.73 s | 2 | 2.483× | 3.31% |
| Balanced | 78.34 s | 12 | 2.524× | 1.65% |
| Thorough | 177.41 s | 32 | 2.565× | 0% |

The table uses separate paired comparisons against tuning disabled. Preparation includes first use and the finite gradient check. The deeper times exclude the prior Quick run and compiler caches may be warm. Maximum relative L2 against off, including changed inputs and replay, was 0.181% or less. This covers one of the 52 device/workload pairs and one synthetic training block. It does not measure optimizer throughput or convergence.

### Reproduce

```bash
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.tuning_regression autotune_logs/graph-panel --device 5090-1 --cases moe512-skew --quick-shared-control --gate
CASE=autotune_logs/graph-panel/5090-1/moe512-skew
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.packed_tuning_swaps "$CASE" autotune_logs/graph-pair --endpoints
```

For a verified case on its original source and device, omit `--endpoints` to run both endpoints and the three single swaps. Use `--shared-only` to compare the two isolated shared candidates, or `--interactions` for the three two-swap combinations. Use a new destination each time. Different attention or affinity plans invalidate the swap test. A new search can select different schedules.
