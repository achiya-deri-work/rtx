# D512 training projections with measured tile order

[Timings and tails](timings.csv) · [Fused prenorm comparison](../../tail/precision/batch/speed/thorough/directions.md) · [Full updates](../../tail/precision/batch/speed/thorough/update/learning/README.md) · [Original 30-shape scorecard](../../coverage.csv)

The quick search now compares a K256 tile order that visits every group of 128 output channels for one input tile before moving to the next input tile. Both HOME 5090s chose it at 32K QKV. The kernel uses the same packed inputs and scales. No extra transpose is needed for this order. Creating the second packed orientation for backward still costs memory traffic. The tuner can write it together with the forward packs or save BF16 and pack columns in backward.

## A faster full step can have a slower forward

The automatic training choice passed both direction targets in 8 of 12 board and shape combinations. Keeping its GEMM tiles and moving column packing to backward wherever it was done in forward cleared both thresholds across all 12. This second comparison is a controlled intervention after tuning. It is separate from a fresh search pinned to BF16 saves.

Each cell shows **forward / backward / combined** speedup over MXFP8. A pass requires at least 1.35× forward and 1.20× backward in all four groups on that card. A dash means packing was already deferred. For each row, the two links point to the full trials, numerical checks and event groups.

| Projection | Tokens | GPU | [Quick search](../README.md) | Deferred | Automatic pass |
|---|---:|---:|---:|---:|:---:|
| QKV | 8K | 0 | [1.578 / 1.442 / 1.478](gpu0-8192-1536.json) | — | yes |
| QKV | 8K | 1 | [1.585 / 1.426 / 1.465](gpu1-8192-1536.json) | — | yes |
| QKV | 16K | 0 | [1.263 / 1.716 / 1.593](gpu0-16384-1536.json) | [1.539 / 1.574 / 1.566](gpu0-16384-1536-deferred.json) | no |
| QKV | 16K | 1 | [1.376 / 1.695 / 1.616](gpu1-16384-1536.json) | [1.692 / 1.537 / 1.568](gpu1-16384-1536-deferred.json) | yes |
| QKV | 32K | 0 | [1.373 / 1.699 / 1.617](gpu0-32768-1536.json) | [1.486 / 1.540 / 1.527](gpu0-32768-1536-deferred.json) | yes |
| QKV | 32K | 1 | [1.363 / 1.681 / 1.602](gpu1-32768-1536.json) | [1.467 / 1.537 / 1.520](gpu1-32768-1536-deferred.json) | yes |
| O | 8K | 0 | [1.496 / 1.982 / 1.857](gpu0-8192-512.json) | — | yes |
| O | 8K | 1 | [1.112 / 2.250 / 1.853](gpu1-8192-512.json) | [1.470 / 2.083 / 1.911](gpu1-8192-512-deferred.json) | no |
| O | 16K | 0 | [1.516 / 2.442 / 2.204](gpu0-16384-512.json) | — | yes |
| O | 16K | 1 | [1.567 / 2.399 / 2.191](gpu1-16384-512.json) | — | yes |
| O | 32K | 0 | [1.168 / 2.834 / 2.299](gpu0-32768-512.json) | [1.519 / 2.364 / 2.170](gpu0-32768-512-deferred.json) | no |
| O | 32K | 1 | [1.222 / 2.767 / 2.284](gpu1-32768-512.json) | [1.535 / 2.363 / 2.168](gpu1-32768-512-deferred.json) | no |

For training, retain the joint objective. The 32K O prepack wins about 5–6% combined despite missing the forward threshold. At 8K on GPU 1 the deferred variant did better in held-out timing. The two leading search times there were within 0.1 µs. Phase measurements come from independent replays against the same MXFP8 plan. Small differences can reflect noise.

## Scope and validation

These are standalone BF16-source projections with direct NVFP4 gradients, fixed 4/6 scaling and stochastic gradient rounding. Both formats pay for activation and weight packing. Neither includes RMSNorm, RoPE, attention, optimization, or preparation for inference. The QKV tensors have width 1536 and O has width 512. The [fused prenorm results](../../tail/precision/batch/speed/thorough/update/stripes/README.md) are a different workload. The registered scorecard is unchanged.

Both formats searched eight distinct schedules per shape. The first-hit NVFP4 search can confirm close trials with a second seven-sample series. MXFP8 has seven samples per trial. Budgets match on candidate count, with different total search time. Each arm uses the fastest observed joint median. Cold tuning preserved the CUDA RNG. Every NVFP4 cache lookup in the second process required zero evaluations. The module used `EdenProjection(weight, gradient_policy="direct").autotune_(x, effort="quick")`. To search only deferred candidates, use `tune_direct_projection(x, weight, prepack=False)` and pass its config to `direct_projection`.

Fullgraph captures of the selected NVFP4 paths reproduced untuned outputs, input and weight gradients, and CUDA RNG progression exactly on three fresh draws. Both formats also passed the FP32 screen for all three tensors. That screen requires cosine above 0.85 and relative L2 below 0.6 and cannot establish convergence. Each direction has 16 event samples per arm, each averaging 12 graph replays. The four groups use ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps. GPU 1 exchanges A and B. Ratios use the reciprocal of the median group NV/MX time ratio. The CSV includes each worst group and empirical p50, p95 and p99 latencies in microseconds.

## Reproduce

Use Torch 2.15.0+cu132 and CuTe DSL 4.9 on SM120. Use a new scratch directory per device. Each replay starts a new Python process.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
for gpu in 0 1; do
    export CUDA_VISIBLE_DEVICES=$gpu
    out=$(mktemp -d)
    reverse=()
    if [[ $gpu == 1 ]]; then reverse=(--reverse); fi
    python -m benchmarks.qualify_direct_raster "$out"
    python -m benchmarks.qualify_direct_raster "$out" --replay "${reverse[@]}"
    python -m benchmarks.qualify_direct_raster "$out" --replay --defer "${reverse[@]}"
    echo "$gpu $out"
done
python -m benchmarks.report_direct_raster
```

The report command checks the archived JSON here. For a new report copy each scratch `M-N/replay.json` to `gpuG-M-N.json` in a separate directory, each `deferred.json` to `gpuG-M-N-deferred.json`, and pass that directory to the report command.

## Earlier source checks

The historical D512 reports include the direct projection file in their source digest. Their original source is recoverable with [this reverse patch](restore_prior.patch). Run the following from the repo root in the same environment to recheck the historical results. It leaves the working tree intact.

```bash
prior=$(mktemp -d)
mkdir -p "$prior/docs/nvfp4_goal"
cp -r rtx benchmarks "$prior/"
cp -r docs/nvfp4_goal/tail "$prior/docs/nvfp4_goal/"
ln -s "$PWD/training_data" "$prior/training_data"
patch -d "$prior" -p1 < docs/nvfp4_goal/published_grid/restore_prior.patch
patch -d "$prior" -p1 < docs/nvfp4_goal/training_tuning/full_n/restore_prior.patch
(
    cd "$prior" && export PYTHONPATH="$PWD"
    python -m benchmarks.report_d512_learning
    python -m benchmarks.report_d512_stripes
)
```
