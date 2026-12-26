# H128 expert gradients with on-demand stochastic rounding

[Packed X transpose](../../../benchmarks/situ_axis_tiles.py) · [Fused rounding](../../../benchmarks/situ_axis_rng.py) · [Product schedules](../../../benchmarks/situ_axis_pairs.py) · [GPU tests](../../../tests/test_situ_axis_tiles.py)

**At 8K the corrected schedule cleared 1.35× forward and backward on every measured group across both boards and both input draws.** At 4K it missed. [The full-step follow-up](../axis_fit/README.md) measured less than 0.5% improvement on replay and tested a cheaper backward rounding policy.

This study holds the [direct down-save policy with the third input scale](../down_save/README.md) fixed. The two 5090s run the full E32 top-four expert layer with D512, H128, balanced shuffled assignments, BF16 inputs and weights, FP32 output and incoming gradient, and all four gradients. The MX control uses MXFP8 forward and backward. All expert preparation runs inside the measured graphs. Shared experts, router decisions and optimizer work enter only the separate training runs.

## What changed

1. Gate/up dW reads normalized BF16 X directly. A 64 × 64 tile now uses 8 KiB of shared memory, half the prior footprint. Adjacent columns share one 32-bit word. Each lane recovers its 16 values in FP32 after one barrier. The unit equalizer and the fixed outer factors remove per-row divisions. The packed scale layout stays unchanged.
2. The single-layer Inductor backward previously allocated 2,359,808 FP32 uniforms at 8K, including unused sign draws. The new path draws one 64-bit seed in a registered stochastic operator. Each lane computes its own four scale rounding samples by logical index in the scale finalizer. This removes 9 MiB of temporary uniforms at 8K and 4.5 MiB at 4K. Both paths retain MS-EDEN and stochastic rounding. The implementation reproduces the Torch 2.15 single-rand Inductor mapping. A full compiled model can batch seeds differently.
3. A separate option forks a CUDA stream for the gate/up weight gradient while the caller computes dX and its reduction. Both outputs belong to the caller. Streams join before the operator returns. The original serial schedule remains available. The [screen](axpair1a.json) also tried forking the down gradient and reversing launch orders.

The [transpose screen](ax0a.json) includes 32- and 64-column tiles, reversed tiles and interleaved rounding blocks. [On-demand rounding](axrng1.json) was then tested on the leading schedules. Each screen compared outputs, gradients and final generator state at three draws. GPU tests check every uniform against compiled Torch, both scale grids against separately materialized draws, the X payload, and three consecutive graph replays.

## How to read the results

[Raw timing summary](timings.csv) · [Audit and table generator](../../../benchmarks/report_situ_axis_tiles.py) · [Ordinary timing](../../../benchmarks/compare_situ_axis_normal.py) · [Zero-row stress](../../../benchmarks/compare_situ_axis_tiles.py)

Each pair uses ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps. Each arm has 16 observations, each averaging 12 consecutive replays. GPU 1 reverses capture and comparison order. Phase ratios divide control time by candidate time using the reciprocal median of within-group candidate/control ratios. The first three ratios compare to the previous NVFP4 implementation. The last three compare to MXFP8. The CSV also includes p50, p95, p99 and the lowest group ratio.

The ordinary timing draw repeats seed 726 from the preceding study. The initial stress benchmark used seed 876 with every ninth X row and every eleventh dY row zeroed. The two benchmarks also differ in their captured graph sets. Comparing between them cannot isolate the causal effect of zeros. Compare arms within a row.

In the labels, x64 means 64-column transpose tiles. The two letters after pair select down and gate/up schedules. s means serial, x means fork with input gradient work submitted first. rng selects on-demand uniforms.

| Input | Schedule | GPU | Tokens | F vs prior | B vs prior | F+B vs prior | F vs MX | B vs MX | F+B vs MX |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ordinary | x64+pairss+rng | 0 | 8192 | 1.004 | 1.067 | 1.045 | 1.400 | 1.390 | 1.394 |
| ordinary | x64+pairss+rng | 0 | 4096 | 1.000 | 1.079 | 1.048 | 1.288 | 1.221 | 1.245 |
| ordinary | x64+pairss+rng | 1 | 4096 | 1.002 | 1.068 | 1.044 | 1.291 | 1.211 | 1.242 |
| ordinary | x64+pairss+rng | 1 | 8192 | 0.992 | 1.068 | 1.041 | 1.385 | 1.406 | 1.399 |
| ordinary | x64+pairsx+rng | 0 | 8192 | 0.965 | 1.102 | 1.055 | 1.346 | 1.436 | 1.405 |
| ordinary | x64+pairsx+rng | 0 | 4096 | 0.992 | 1.021 | 1.010 | 1.266 | 1.160 | 1.198 |
| ordinary | x64+pairsx+rng | 1 | 4096 | 1.001 | 1.097 | 1.060 | 1.287 | 1.243 | 1.262 |
| ordinary | x64+pairsx+rng | 1 | 8192 | 0.930 | 1.101 | 1.041 | 1.307 | 1.449 | 1.400 |
| zeros | x64+pairsx | 0 | 8192 | 0.967 | 1.042 | 1.016 | 1.254 | 1.301 | 1.285 |
| zeros | x64+pairsx | 0 | 4096 | 0.995 | 0.977 | 0.985 | 1.207 | 1.057 | 1.111 |
| zeros | x64+pairsx | 1 | 4096 | 0.997 | 1.038 | 1.023 | 1.220 | 1.114 | 1.153 |
| zeros | x64+pairsx | 1 | 8192 | 0.941 | 1.045 | 1.007 | 1.216 | 1.328 | 1.289 |
| zeros | x64+pairsx+rng | 0 | 8192 | 0.977 | 1.096 | 1.053 | 1.272 | 1.367 | 1.333 |
| zeros | x64+pairsx+rng | 0 | 4096 | 0.998 | 1.023 | 1.015 | 1.204 | 1.106 | 1.143 |
| zeros | x64+pairsx+rng | 1 | 4096 | 0.994 | 1.074 | 1.045 | 1.219 | 1.162 | 1.183 |
| zeros | x64+pairsx+rng | 1 | 8192 | 0.933 | 1.105 | 1.044 | 1.211 | 1.406 | 1.333 |
| zeros | x64+pairss+rng | 0 | 8192 | 1.000 | 1.068 | 1.044 | 1.296 | 1.331 | 1.320 |
| zeros | x64+pairss+rng | 0 | 4096 | 1.003 | 1.053 | 1.033 | 1.200 | 1.140 | 1.163 |
| zeros | x64+pairss+rng | 1 | 4096 | 1.002 | 1.075 | 1.047 | 1.222 | 1.145 | 1.172 |
| zeros | x64+pairss+rng | 1 | 8192 | 0.973 | 1.087 | 1.046 | 1.260 | 1.383 | 1.340 |

**The serial schedule passes both phases in every group on the ordinary 8K workload.** Across eight groups the minimum ratios are 1.358× forward and 1.371× backward. The parallel schedule improves joint speed slightly on GPU 0 but misses forward on both boards. A forward replay follows the previous backward, so backward scheduling can change the time measured for forward even with identical forward kernels. [Coverage by schedule and input](coverage.csv) keeps those ratios together. At 4K, the serial variant needs about another 2 µs forward and 7 µs backward to reach the median targets.

## Training

[Runner](../../../benchmarks/train_situ_axis_tiles.py) · [Per-seed results](train/training.csv) · [Prior runs](../down_save/train/third/)

The serial policy repeats the 49M causal MoE recipe at 8K with the same seeds 711–713, TinyStories training and validation windows, optimizers and boards. Each run has 600 updates. The runner checks initial native metrics, initialization, token hashes, recipe and all seven evaluation points. Common loss evaluates the learned weights in BF16. The rates include optimizer updates and omit the first 100 steps and evaluation. These sequential runs verify model integration and give a rough throughput comparison. They cannot resolve small training speed differences as well as interleaved trials.

| Optimizer | Policy | Native loss | Accuracy % | Common loss | k targets/s | Peak MiB |
|---|---|---:|---:|---:|---:|---:|
| AdamW | Prior | 1.00475 | 69.401 | 1.00341 | 542.4 | 2155.0 |
| AdamW | Serial inline | 1.00866 | 69.314 | 1.00703 | 531.2 | 2143.5 |
| Muon | Prior | 0.92956 | 71.537 | 0.92587 | 383.4 | 1963.5 |
| Muon | Serial inline | 0.92853 | 71.621 | 0.92589 | 378.4 | 1949.7 |

All six training runs completed with finite gradients and validation metrics. The new policy saves 11–14 MiB at peak. Mean compiled training rates fell by 2.1% with AdamW and 1.3% with Muon. Native loss was 0.00391 higher on AdamW and 0.00103 lower on Muon. The model results support keeping this schedule experimental. Per-layer seed generation, batching across the full model and the effect of graph replay deserve a separate controlled comparison.

## Isolating zeros

[Profiler](../../../benchmarks/profile_situ_axis_tiles.py) · [8K trace](axtrace0.json) · [4K trace](axtrace1.json)

The profiler replays the same CUDA Graphs with the same seed-726 inputs. It changes X, dY or both in place before replay. The table gives kernel medians across 12 replays. Times are in µs. The subscript-free dY pack here prepares the transposed down-weight gradient input.

| Tokens | X rows zero | dY rows zero | Gate/up projection | Transposed dY pack |
|---|---|---|---:|---:|
| 8192 | None | None | 22.5 | 12.3 |
| 8192 | Every ninth | None | 27.6 | 12.1 |
| 8192 | None | Every eleventh | 22.5 | 18.3 |
| 8192 | Every ninth | Every eleventh | 27.5 | 18.1 |
| 4096 | None | None | 11.2 | 6.1 |
| 4096 | Every ninth | Every eleventh | 13.0 | 9.6 |

### Corrected division for zero rows

[Comparison script](../../../benchmarks/compare_situ_axis_zero.py) · [Stress GPU 0](axzero0.json) · [Stress GPU 1](axzero1.json) · [Ordinary GPU 0](axsafe0.json) · [Ordinary GPU 1](axsafe1.json)

The zero-row follow-up reuses the existing corrected FP32 gate epilogue and enables the existing zero-safe reciprocal refinement for the transposed dY quantizer. In a mixed block, zero entries no longer force all lanes through the division fallback. Small nonzero values outside the refinement range still take the guarded path. Both changes retain MS-EDEN and stochastic scale rounding. The screen separately tests the dY change before combining it with the gate. All outputs and gradients agree with the unmodified direct policy on the tested draws, including zero rows and very small gradients. This checks the sampled values only. The short model training above used the serial inline version before these two changes.

| Input | Schedule | GPU | Tokens | F vs serial | B vs serial | F+B vs serial | F vs MX | B vs MX | F+B vs MX |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| zeros | corrected | 0 | 8192 | 1.097 | 1.033 | 1.054 | 1.400 | 1.400 | 1.400 |
| zeros | corrected | 0 | 4096 | 1.039 | 1.052 | 1.046 | 1.250 | 1.199 | 1.216 |
| zeros | corrected | 1 | 8192 | 1.056 | 1.035 | 1.041 | 1.379 | 1.418 | 1.406 |
| zeros | corrected | 1 | 4096 | 1.012 | 1.047 | 1.035 | 1.230 | 1.213 | 1.220 |
| ordinary | corrected | 0 | 8192 | 1.020 | 0.993 | 1.002 | 1.406 | 1.404 | 1.405 |
| ordinary | corrected | 1 | 8192 | 0.989 | 0.995 | 0.993 | 1.382 | 1.424 | 1.410 |

The corrected schedule cleared both phases on both 8K input draws on both boards. Across 16 groups the minimum was 1.353× forward and 1.382× backward. The 4K case remains below target. Only the stress draw got an additional paired run for this corrected 4K schedule.

## Reproduction

Use fresh output directories and idle devices. For each board set GPU to 0 or 1. The training checks require the original local data and matching device identity.

```bash
out=$(mktemp -d)
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=4
for gpu in 0 1; do
    export CUDA_VISIBLE_DEVICES="$gpu"
    args=(0 5)
    rev=()
    opt=adamw
    idx=0
    if [ "$gpu" = 1 ]; then
        args=(5 0)
        rev=(--reverse)
        opt=muon
        idx=5
    fi
    for prefix in axconfirm axrngconfirm axserial; do
        tag=x64+pairsx
        if [ "$prefix" = axrngconfirm ]; then tag=x64+pairsx+rng; fi
        if [ "$prefix" = axserial ]; then tag=x64+pairss+rng; fi
        python -m benchmarks.compare_situ_axis_tiles "$out/$prefix$gpu.json" "${args[@]}" "${rev[@]}" --confirm "$tag"
    done
    python -m benchmarks.compare_situ_axis_normal "$out" "${rev[@]}"
    python -m benchmarks.compare_situ_axis_zero "$out/axzero$gpu.json" "${rev[@]}"
    python -m benchmarks.compare_situ_axis_zero "$out/axsafe$gpu.json" "${rev[@]}" --ordinary
    python -m benchmarks.train_situ_axis_tiles "$out/train" "$opt"
    nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$out/axtrace$gpu" python -m benchmarks.profile_situ_axis_tiles "$idx"
    python -m benchmarks.report_situ_mx "$out/axtrace$gpu.sqlite" "$out/axtrace$gpu.json"
done
python -m benchmarks.report_situ_axis_tiles "$out"
python -m benchmarks.train_situ_axis_tiles "$out/train" report
python -m pytest -q tests/test_situ_axis_tiles.py tests/test_situ_axis_report.py tests/test_situ_down_save.py tests/test_situ_down_report.py
```
