# Transformer tuning regression benchmark

This benchmark asks how much performance an effort level leaves on the table. It measures one compiled training block with the same precision, weights, input, upstream gradient and packing at four settings. It uses the ordinary recipe from the [five-model suite](model_autotune.md). The optional [block refinement pass](transformer_autotuning.md) is outside the comparison.

For a breakdown of first-hit latency, compiler work and fresh-process reuse, see the [startup profiler and P0 measurements](tuning_startup.md).

The [expert cache and packed MoE follow-up](tuning_reuse_and_packed.md) isolates the original Thorough slowdown. The benchmark now times shared MLPs under outer CUDA Graph replay. Add `--quick-shared-control` to qualify deeper shared MLP searches against the measured Quick winner. This option requires a new run directory when changing an existing campaign. Each deeper arm starts with only that one winner and still measures new candidates.

## Run a shard

Run from the repository root with the RTX environment active and one idle GPU visible. A short first run can use one fixed case.

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.tuning_regression autotune_logs/quality-r0 \
    --device 5090-0 --cases dense512 --rotation 0 --gate
```

Select the appropriate label from `5090-0`, `5090-1`, `5070-laptop` and `5060-laptop`. The suffix distinguishes two physical 5090s. The benchmark records the actual UUID and rejects a GPU counted twice. CUDA and `nvidia-smi` must be available. Shared compute jobs block a run.

Omit `--cases` for the entire 13-case panel on one device. Use `--cases dense512-rotate0 moe512-skew` to measure just those cases. With the same root, completed cases are read back and missing ones run. An interrupted search leaves its evidence in place and starts with fresh winners on retry. Use a new root for a changed source tree, software stack, GPU assignment, rotation or independent repeat.

Each machine writes its own labelled directory under the run root. Collect those directories under one root to report all devices. The report requires no CUDA context.

```bash
python -m benchmarks.tuning_regression autotune_logs/quality-r0 --report-only
python -m benchmarks.tuning_regression autotune_logs/quality-r1 --rotation 1 \
    --report-only --baseline autotune_logs/quality-r0/scorecard.json --gate
```

The Markdown scorecard lists missing cases. The JSON scorecard retains the normalized timing ratios and comparison flags. Individual `verified.json` files contain raw event times, GPU observations, installed winners, cold search costs, numerical errors and memory counters. Direct confirmations are bound to the exact verification record by SHA-256.

## Coverage and interpretation

- Run the five original cases and their `-alt` variants. Token counts are 2,048 and 4,096 for dense512, 8,192 and 4,096 for dense1024, 4,096 and 8,192 for moe512, 30,720 and 15,360 for moe768, and 25,600 and 12,800 for moe1b.
- `moe512-skew` packs nine image sequences with 64–1,444 tokens each. It shares the 4,096-token total of the original six-image pack. Attention uses the offsets. Routing balances across the flattened pool.
- Advance `--rotation` for each independent campaign. Two additional packs rotate through the dense and sparse architectures. The first 12 rotations have disjoint holdouts, then the shapes repeat. These are new relative to the fixed panel. There is no claim that an external predictor has never seen them.
- Each quick, balanced and thorough search uses a fresh process and an independent RTX winner directory. Cold seconds cover model setup, first-use search and an eager forward/backward check. Compiler and driver caches can already be populated. The verification process requires every expected winner to reload. All four arms are compiled before timing. Compile seconds sum Dynamo forward compilation and lazy Inductor backward compilation when reported by Torch. They are incremental, in off → quick → balanced → thorough order. Later arms can benefit from compiler reuse. Raw setup time includes warmup and graph capture.
- Peak MiB is the extra allocated CUDA memory for a warmed forward and backward above the live baseline, excluding resident model storage. The raw records also include peak allocated memory during cold preparation. Throughput counts useful tokens in a replayed forward and backward block. It excludes the rest of the stack, data loading, optimizer and compilation.
- Check output, input gradient and aggregate parameter gradient within 1% relative L2 against off, then change both input and upstream gradient and compare a direct call to the compiled step against its graph replay. The benchmark uses synthetic data and measures no training convergence.
- Each effort has a separate adjacent off comparison in the order ABBABAAB, BAABABBA, BAABABBA, ABBABAAB, with four seconds between groups. For each group divide the arm's median time by its paired off median. The median of those ratios is normalized latency. Relative speed is its reciprocal. The gap is the percentage excess normalized latency over the fastest measured setting, including off. The observed best is a lower bound on what a broader search could find.

## Regression checks

The screen carries forward the suite's 95% throughput target for quick and 98% for balanced. It also applies 98% to thorough. All three are relative to the fastest setting in the row. When even the nearest group times miss the target, the runner directly compares the two cached schedules in another process. If any direct group meets the target, the indirect miss becomes a review flag. A comparison against off already has direct timings.

`--gate` returns a nonzero exit status for missing requested rows, gaps below four seconds, a consistent slowdown above 2% against off, or a budget miss. With `--baseline`, an increase above 2% in normalized latency across all groups against the matched historical row also fails. Historical screening requires matching hardware and software and allows changed RTX source. Unmatched holdouts have no historical verdict. Use `--device` and `--cases` to narrow the gate. Without a device, report-only gating expects all four devices.

## First incremental run on two RTX 5090s

The [measurement records](tuning_regression_5090.json) contain all timing groups and the independent confirmations. The code was the working tree based on `90da666` with the local autotuning changes, Torch 2.15.0+cu132 and CuTe DSL 4.9.0. The runtime source fingerprint is included. Both desktop GPUs were otherwise idle.

| GPU | Workload | Quick vs off | Balanced vs off | Thorough vs off | Cold seconds Q / B / T |
|---|---|---:|---:|---:|---:|
| 0 | dense512, 2,048 tokens | 1.114× | 1.090× | 1.116× | 23 / 33 / 66 |
| 0 | dense512 rotated pack, 3,584 tokens | 1.118× | 1.120× | 1.124× | 25 / 39 / 70 |
| 1 | moe512 skew, 4,096 tokens | 2.489× | 2.476× | 2.328× | 44 / 88 / 183 |

**Thorough missed the packed MoE target.** Direct replay measured 7.77% higher latency than quick. An independent pair gave 7.80%. Both selected the same attention and affinity schedules. Routing, routed experts and the shared MLP changed together, so attribution needs separate comparisons.

The estimated dense512 balanced gap of 2.42% shrank to 0.32% in a direct comparison against thorough. Its MLP differed while the attention plan stayed fixed. The screen marks it for review. The largest relative L2 error across the three primary comparisons was 0.183% or less.

This run covered three of 52 device and workload pairs. The 5070 laptop did not respond to SSH and the 5060 laptop's Linux CUDA driver reported no device. Unmeasured cases are listed in the records.
