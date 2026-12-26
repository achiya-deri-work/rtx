# E32 input and weight maxima on SM120

The [backward profile](../e32_profile/README.md) identified a schedule mismatch. Here **every NVFP4 finalist uses the same specialized E32 backward**. The new forward option reduces input and weight peaks directly to the outer factors. At 8,192 tokens this recovered about 4% forward throughput on both RTX 5090s. The first paired comparisons reached 1.33× full MXFP8 on forward and 1.40–1.44× on backward.

## Cached choices in compiled training

One D512 SiTU layer with 32 H128 experts, top four, supplied balanced assignments, current BF16 model weights, FP32 upstream gradient and AdamW. The NVFP4 arms use exact current optimizer summaries and prepare both weight orientations during forward. `peak_warps=0` uses the old two-stage scan. All arms use the same inputs and initial weights. MXFP8 covers all six expert products. Ratios above one favor the reloaded schedule.

| Tokens | GPU | Peak warps | F / MX | B / MX | F+B / MX | Update / MX | F / prior NV | F+B / prior NV | Update / prior NV |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 0 | 16 | 1.231 | 1.167 | 1.190 | 1.098 | 1.020 | 1.005 | 1.006 |
| 4,096 | 1 | 4 | 1.214 | 1.156 | 1.175 | 1.098 | 1.012 | 1.001 | 1.003 |
| 8,192 | 0 | 16 | 1.333 | 1.398 | 1.374 | 1.203 | 1.040 | 1.010 | 0.984 |
| 8,192 | 1 | 16 | 1.332 | 1.439 | 1.400 | 1.231 | 1.039 | 1.012 | 1.010 |

At 8K the pooled forward medians were 68.43 and 67.72 µs. Reaching 1.35× the corresponding MXFP8 median requires saving another 0.89 µs on each board. The weakest forward groups reached 1.317× and 1.301×. The 4K floor still misses both targets. Capture peak allocated bytes above baseline matched the old NVFP4 path in all four cases. Update includes clipping, AdamW and writing current summaries. The router, shared expert and outer model are excluded.

## Does the 8K update regression follow the board?

Reversing construction and measurement order moved the regression to the other board. With NVFP4 built first, the new graph's optimizer took 130.9 µs on GPU 0 and 130.1 µs on GPU 1. With MXFP8 built first it took 123.2 and 121.9 µs. The prior NVFP4 optimizer took 122.6–123.9 µs across all four runs. The profiler did not isolate the mechanism inside AdamW.

| Board | Build first | F / prior NV | F+B / prior NV | Update / prior NV | F / MX | B / MX | F+B / MX | Update / MX |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [GPU 0](mirror0.json) | MX | 1.034 | 1.012 | 1.010 | 1.341 | 1.407 | 1.383 | 1.221 |
| [GPU 1](mirror1.json) | NV | 1.041 | 1.014 | 0.984 | 1.324 | 1.427 | 1.390 | 1.207 |

Forward improved in all four 8K comparisons. The full update regression followed the order. Keep this as an F+B tuning option. There is no consistent optimizer-inclusive win over the previous NVFP4 schedule. To reproduce the second comparison, repeat the final command below in another process with a fresh output file, add `--ids 0`, and flip `--reverse`.

## Why this choice

* The [CuTe reduction](../../../../rtx/kernels/situ_published.py) masks BF16 signs, reduces magnitude pairs with packed unsigned maxima and retains the existing per-row equalizer and division. Each CTA publishes one nonnegative FP32 factor via unsigned maximum to a freshly zeroed buffer. Every CTA belongs to just one range. The clamp and positive multiplier are monotone. FP32 scales and the 4/6 selection are unchanged.
* The preparation screen varied packing direction, down-weight overlap, reduction method, CTA size and input versus weight stream order. All 48 schedules per workload reproduced all packed buffers through gate/up on four input distributions. Independent streams lost to a joint scan on both sizes and boards. Faster packing and fewer launches helped more than trying to make the input scan concurrent with weight packing.
* The second screen tested 24 down-projection store and token-reduction combinations on the fastest preparation. At 8K a store variant reached 1.378× forward against MXFP8 on GPU 0. GPU 1 picked the standard store and reached 1.330×. Store variants remain in the benchmark. The main table measures the actual persistent choices with standard stores.
* The [experimental tuner](../../../../rtx/autotune/situ_published.py) has 30 legal choices for E32 D512 at 4K and 8K. Its first ten cover the old serial and fully overlapped controls and both direct sizes, directions and overlap amounts of zero and one quarter. Other shapes retain ten choices. The context revision changed to separate old journals. Cold searches took 8.5–11.8 s. All four winners reloaded in 1.7–4.4 ms without changing the RNG or trial journal.
* Tuning measures eager graph F+B. The holdout uses the [specialized compiled backward harness](../../../../benchmarks/profile_situ_e32_paths.py), which remains benchmark-only. A caller can use the returned configuration with [published_situ_experts](../../../../rtx/experimental_situ_step.py) as in the [existing example](../published/README.md). Ordinary calls keep the old two-stage scan. The specialized backward timings require the study harness.

## Validation

Each compiled NVFP4 alternative matched outputs, four gradients, updated parameters and optimizer state, norm, refreshed summaries and RNG on three changed updates. Timed NVFP4 pairs checked final state again. Measurements used four groups of eight samples with six updates per sample, in ABBABAAB, BAABABBA, BAABABBA, ABBABAAB order or its complement with four-second gaps. Ratios use the reciprocal median of group time ratios. The JSON includes individual samples, percentiles, capture memory, oracle checks and construction times. These experiments do not establish convergence.

| Stage | GPU 0 | GPU 1 |
|---|---|---|
| Prefix screen | [48 choices](screen0.json) | [48 choices](screen1.json) |
| Down and combine | [24 choices](down0.json) | [24 choices](down1.json) |
| Offline finalists | [Compiled](finalists0.json) | [Compiled](finalists1.json) |
| First hit | [Search](search0.json) · [Reload](reload0.json) | [Search](search1.json) · [Reload](reload1.json) |
| Reloaded plan | [Paired](paired0.json) | [Paired](paired1.json) |

Run in the repository root with Torch 2.15.0+cu132, CuTe DSL 4.9, one visible idle 5090, and a new result directory. Pass `--reverse` to the screen and comparison commands on the second board.

```bash
out=$(mktemp -d)
python -m benchmarks.screen_situ_e32_prefix "$out/screen.json"
python -m benchmarks.tune_situ_e32_forward "$out/screen.json" "$out/down.json"
python -m benchmarks.compare_situ_e32_prefix "$out/down.json" "$out/finalists.json"
python -m benchmarks.tune_situ_publish_split "$out/cache" 0 5
python -m benchmarks.tune_situ_publish_split "$out/cache" 0 5 --reload
python -m benchmarks.compare_situ_e32_prefix "$out/cache/reload.json" "$out/paired.json"
```
