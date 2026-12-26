# H128 expert input gradients at 32K tokens

[Complete updates](summary.csv) · [Timings, setup and quality](times.csv) · [Routed expert phases](phases.csv) · [Nsight kernel costs](kernels.csv) · [GEMM and reduction screen](movement.csv) · [Token transpose screen](stripes.csv)

The [next comparison](banks/README.md) shares packed inputs between the routed and shared experts. It brings E128 to 1.231× and reduces the remaining gap to 1.84 ms.

## Complete training

**E64 cleared 1.30× in all eight groups across two processes with little margin. At this stage E128 needed 2.11 ms per update at the measured MXFP8 speed.** These are matched 32,768-token causal TinyStories runs on the HOME RTX 5090s. The baseline is the [aligned head](../prenorm/README.md) with deterministic BF16 SDPA, paired QK, gradient packing, prenorm and four H128 MoE blocks. Both arms include the same routing, five-step Muon and AdamW. The hidden linears use the indicated precision in both directions. All experimental schedules here were supplied explicitly.

| Model | Cumulative changes | MXFP8 ms | NVFP4 ms | F+B | Full step | Minimum group | NVFP4 targets/s |
|---|---|---:|---:|---:|---:|---:|---:|
| E64 D1024 top-8 | Aligned head | 59.02 | 46.67 | 1.306× | 1.265× | 1.263× | 702,121 |
| E64 | + dX panels | 59.02 | 45.74 | 1.337× | 1.290× | 1.289× | 716,351 |
| E64 | + graph cast | 59.02 | 45.55 | 1.344× | 1.296× | 1.294× | 719,432 |
| E64 | + channel stripes | 59.03 | 45.20 | 1.359× | **1.306×** | **1.303×** | **724,948** |
| E64 | Fresh process, same stripes | 59.03 | 45.21 | 1.358× | **1.306×** | **1.303×** | **724,745** |
| E128 D768 top-4 | Aligned head | 42.53 | 35.69 | 1.244× | 1.191× | 1.187× | 918,100 |
| E128 | + dX panels | 42.52 | 35.06 | 1.274× | 1.213× | 1.208× | 934,579 |
| E128 | + graph cast | 42.54 | 34.94 | 1.280× | 1.217× | 1.213× | 937,734 |
| E128 | + channel stripes | 42.54 | 34.83 | 1.284× | **1.221×** | 1.217× | **940,804** |

Each pair ran on one GPU with identical initial weights, seed 711, 64 sequences of length 512, tokenizer and data order. E64 used GPU 1 and E128 used GPU 0. Compiled model and loss, explicit graph replay of the entire update, 12 setup steps then 512 timed steps per arm. Each of the 16 samples averages 32 updates. Orders were ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps and labels reversed on GPU 1. Full step is the ratio of p50 times. Group ratios use within-group medians. Phase timings come from separate captures. Setup and validation are excluded.

The audit verifies all 524 loss, accuracy and gradient norm observations plus five validation checkpoints against the original aligned-head run in each format. Every recorded value matched. Final NVFP4 validation loss still trails MXFP8 by 0.01284 on E64 and 0.02189 on E128. There is no new convergence claim. For E64 the measured median margin is 0.21 ms. A [fresh process on the same device](hdxrepeat64.json) reproduced the result with a 0.19 ms margin. This repeat uses the same data and seed. E128 differences smaller than 1% between variants remain inconclusive.

## Input gradient panels

The [previous run](../prenorm/README.md) already combined the forward projection in 128-column panels. Its input gradient still wrote every expert contribution to a full BF16 temporary before summing in route order. The four-width screen selected 128 columns for both models by median joint time. The temporary fell from 512 to 64 MiB on E64 and from 192 to 32 MiB on E128. The same number of logical elements still pass through scratch. The smaller temporary has little impact on peak allocation elsewhere in the step.

| Bank | dX widths screened | Routed forward | Routed backward | Joint | Worst backward group |
|---|---|---:|---:|---:|---:|
| [E64, D1024, top-8](hdx64.json) | Full, 128, 256, 512 | 1.670× | 1.651× | 1.657× | 1.649× |
| [E128, D768, top-4](hdx128.json) | Full, 128, 256, 384 | 1.723× | 1.838× | 1.800× | 1.837× |

This comparison includes expert preparation, both projections, activation, reduction, both weight gradients, dX and the route-weight gradient with fixed assignments. It uses published maxima on NVFP4 and the original saved-state MXFP8 control. Each width had to match the unpanelled NVFP4 forward and four gradients exactly and pass a separate FP32 reference screen. The held-out ratios compare against genuine MXFP8 in four groups of four samples per arm, 12 graph replays per sample.

## What changed in the compiled decoder

The optional graph cast exposes the existing BF16 rounding of the incoming gradient before the dY scatter. The registered kernel then reads BF16 directly. The downstream shared branch and routed branch both feed a BF16 residual. This differs from a standalone functional call with an arbitrary FP32 upstream gradient, where the original fused conversion can be cheaper.

The trace covers 12 verified graph replays per arm after 12 warmup steps. The table compares the original aligned head with both panel and cast changes. Each entry is a median of the summed duration per update in milliseconds. These durations can overlap.

| NVFP4 kernel | E64 before → after | E128 before → after |
|---|---:|---:|
| Token reductions | 2.272 → 1.297 | 0.844 → 0.407 |
| dY scatter | 0.947 → 0.593 | 0.538 → 0.269 |
| Token gather and transpose | 0.988 → 1.110 | 0.297 → 0.430 |

The extra transpose time prompted a second test. Instead of processing all channels of a 64-slot tile together, the new schedule processes a 64-channel stripe across all expert slots before moving on. It uses 128 threads per CTA. On randomized balanced inputs, E64 improved from 269.55 to 227.76 µs. E128 slowed from 87.49 to 94.80 µs. Each timing is the median of 12 samples of 24 replays. Every variant matched the reference payload and scale bytes with changing assignments, signs, zeros, tiny values, large values and invalid slots. Cache reuse is a hypothesis. These measurements do not establish a DRAM hit rate.

The [E64](hdxback64.json) and [E128](hdxback128.json) eight-plan screens varied the backward GEMM K tiles, X and Z operand geometry, CTA order and derivative cache hints. Held-out joint time changed by less than 0.3% for either winner. The [movement screen](movement.csv) tested 36 dX and 12 forward configurations per GPU with packed synthetic inputs. The fastest E128 dX schedule saved only 5 µs per layer. Keep the previous GEMM and reduction schedules.

## Where E128 still spends time

The [final E128 trace](stripe128.csv) covers 12 graph replays per arm. The striped transpose now takes 0.351 ms compared with 0.430 ms after the graph cast. This differs from the isolated repeated-kernel comparison. The producer and other intervening work change the timing. The whole-update effect of the last change is small.

| Component | MXFP8 ms | NVFP4 ms |
|---|---:|---:|
| Named RTX routing kernels | 5.319 | 5.466 |
| BF16 attention core and backward helpers | 3.324 | 3.329 |
| Clipping and optimizer, separately timed | 7.660 | 7.676 |

The first two rows sum per-kernel medians and exclude the router projection and any work outside the named kernels. The optimizer phase comes from the independent step benchmark. Avoid adding these numbers to estimate full latency. The clip and optimizer phases are nearly identical. Even without them, forward and backward together reached only 1.284×. That leaves two routes to 1.30× for the whole step. At fixed MXFP8 time, NVFP4 needs 2.11 ms of savings. Equal savings in both arms would require about 9.14 ms each, from (1.30 × 34.83 − 42.54) / 0.30. Prioritize both the precision-specific path and the large common workloads.

## Autotuning

In the dynamic square H128 search, both dY orders now fit in the first eight candidates for full balanced pools with capacity at least 1,024, expanded packed input at least 48 MiB and multiple eligible down widths including 128. The new version 28 applies to this search only. The full-update comparison above uses optimizer-published weight maxima. The following separate cold searches recompute those maxima and use eager graph capture.

| Dynamic bank | Original dY order, ms | Striped dY, ms | First-hit winner |
|---|---:|---:|---|
| [E64 trials](tune64/observations.jsonl) | 3.2223 | 3.1455 | [Striped](tune64/selected.json) |
| [E128 trials](tune128/observations.jsonl) | 1.2652 | 1.2675 | [Original](tune128/selected.json) |

The two candidate configurations differ only in the dY tile. All 16 trials passed the runtime checks. Both winners were read from cache by a second Python process without appending trials or changing CUDA RNG state. E128's 0.18% difference is within timing noise.

## Reproduction

Run from the checkout with the archived stack, data and device UUIDs. Use GPU 1 with E=64 and GPU 0 with E=128. The tools create new files in a scratch directory. The report and tests read the archived records.

```bash
export CUDA_VISIBLE_DEVICES=1 E=64 CUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCHINDUCTOR_COMPILE_THREADS=4 OMP_NUM_THREADS=4
root=docs/nvfp4_goal/published_grid/model/batch
out=$(mktemp -d)
base="$root/prenorm/hpr${E}head.json"
python -m benchmarks.probe_situ_h128_panels "$base" "$out/hdx$E.json" --dx
python -m benchmarks.probe_situ_h128_movement "$base" "$out/hdxmove$E.json"
python -m benchmarks.probe_situ_h128_backward "$E" "$out/hdxback$E.json"
python -m benchmarks.probe_situ_token_tile "$out/hdxstripe$E.json" "$E" --large
python -m benchmarks.compare_situ_h128_attention "$E" packed "$out/hdxmodel$E.json" --align-head --dx-panel 128
python -m benchmarks.compare_situ_h128_attention "$E" packed "$out/hdxcast$E.json" --align-head --dx-panel 128 --graph-cast
python -m benchmarks.compare_situ_h128_attention "$E" packed "$out/hdxorder$E.json" --align-head --dx-panel 128 --graph-cast --token-stripe
python -m benchmarks.tune_situ_h128_pool "$E" "$out/tune$E"
python -m benchmarks.tune_situ_h128_pool "$E" "$out/tune$E" --reload
nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$out/trace" python -m benchmarks.profile_situ_published_model "$out/hdxcast$E.json"
python -m benchmarks.report_situ_model_trace "$out/kernels.csv" "$out/trace.sqlite" --split-gemm
python -m pytest -q tests/test_situ_h128_dx.py tests/test_situ_published_grid.py tests/test_situ_scatter_dy.py tests/test_situ_overlap.py
```
