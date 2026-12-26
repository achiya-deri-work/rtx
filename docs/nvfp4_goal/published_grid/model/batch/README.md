# Larger H128 training pools on the two HOME RTX 5090s

[Full updates and phase times](timings.csv) · [Paired ratios](speedups.csv) · [Layer measurements](layers.csv) · [Original kernels at 32K](before.csv) · [QB benchmark](columns.json)

[Later paired QK and gradient packing measurements](attention/README.md) reached 1.260× and 1.184× at 32K with BF16 SDPA.

## Routing and panel scorecard

**All 16 layer comparisons met their two phase targets after the targeted schedule changes.** None of the four complete training comparisons reached 1.30×. The largest whole-update win against the original NVFP4 implementation was 40.5%. MXFP8 also benefits from both router improvements.

| Model and tokens | QKV F/B | O F/B | Shared SiTU F/B | Routed SiTU F/B | Whole update | NVFP4 targets/s | NVFP4 gain vs original | Remaining ms for 1.30× |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E64 16K | 1.698 / 1.506 | 1.653 / 1.768 | 1.517 / 1.469 | 1.944 / 1.681 | 1.210× | 554,817 | +16.6% | 2.08 |
| E64 32K | 1.762 / 1.516 | 1.420 / 1.819 | 1.535 / 1.493 | 1.650 / 1.498 | 1.212× | 599,442 | +16.8% | 3.73 |
| E128 16K | 1.646 / 1.447 | 1.656 / 1.900 | 1.500 / 1.456 | 1.484 / 1.711 | 1.128× | 658,956 | +32.5% | 3.32 |
| E128 32K | 1.645 / 1.425 | 1.401 / 1.982 | 1.549 / 1.419 | 1.736 / 1.530 | 1.142× | 781,456 | +40.5% | 5.04 |

The [original layer checks](layers.csv) passed 12/16. The [three panel follow-ups](panels.csv) and [output projection follow-up](output.csv) passed all four groups separately in both directions. Each projection requires 1.35× forward and 1.20× backward. Each SiTU role requires 1.35× in both directions. This is a result for these two models and two batch sizes with published maxima. The [original 30-shape sweep](../../../overview.md) remains separate. The output projection follow-up is an isolated result. Whole updates include the panel changes and the original output projection in both formats.

### Routed forward

The previous down projection wrote a BF16 panel covering half the hidden width before combining the experts. With 32K tokens, the E64 temporary was 256 MiB and E128 used 96 MiB. Restricting each write and combine to 128 columns reduced the temporary to 64 MiB and 32 MiB, respectively. The total logical output size is unchanged. The experiment did not measure cache hit rates.

Each of the three misses received four forward width trials with the previous schedule held fixed elsewhere. The [probe](../../../../../benchmarks/probe_situ_h128_panels.py) checked all four outputs and gradients against FP32 and required bitwise agreement among NVFP4 widths. The lowest forward median selected 128 on all three. The subsequent timing groups used the previous full MXFP8 bank unchanged. At E64, routed forward rose from 1.315× to 1.944× at 16K and 1.259× to 1.650× at 32K. E128 at 32K improved from 1.283× to 1.736×. E128 at 16K already passed and kept its original width. All three new complete training pairs reproduced every checked training and validation result of the original run in each precision.

The dynamic square expert tuner now contrasts 128 columns and the larger panel with the same fused gate, direct scatter and streaming derivative in the first eight trials for eligible large expansions. Actual ranking remains measurement based. The published-maxima benchmark is a separate experimental caller.

### Output projection

The original E128 32K O forward median was 1.354× with a 1.342× minimum. The [four-way screen in each format](oreview128.json) retained the MXFP8 configuration and selected NVFP4 K256 with all output tiles visited consecutively. The screen held backward fixed and required exact outputs and gradients and a 1.5% forward saving to change plans. The fresh paired comparison reached 1.401× with a 1.397× minimum.

## Router changes before panel tuning

With only the routing changes, neither complete model reaches 1.30× over equally optimized MXFP8. The largest gain relative to the original **NVFP4** implementation was 38.2% on E128 at 32K. The corresponding MXFP8 gain was 34.0%. Holding precision fixed and changing the router answers a separate question from comparing precisions.

| Model | Tokens | Rows per expert | MXFP8 ms, old → new | NVFP4 ms, old → new | NVFP4 targets/s | NVFP4 vs old NVFP4 | NVFP4 vs new MXFP8 | Further ms to save for 1.30× |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E64 D1024 top-8 | 16,384 | 2,048 | 39.82 → 35.69 | 34.45 → 30.32 | 540,351 | +13.6% | 1.179× | 2.86 |
| E64 D1024 top-8 | 32,768 | 4,096 | 74.37 → 66.16 | 63.84 → 55.64 | 588,969 | +14.7% | 1.190× | 4.74 |
| E128 D768 top-4 | 16,384 | 512 | 36.15 → 28.00 | 32.94 → 24.86 | 658,956 | +32.5% | 1.128× | 3.32 |
| E128 D768 top-4 | 32,768 | 1,024 | 64.33 → 47.99 | 58.92 → 42.64 | 768,486 | +38.2% | 1.125× | 5.72 |

At 32K the E128 NVFP4 forward phase fell from 27.29 to 15.41 ms, backward fell from 24.35 to 19.93 ms, and clipping plus optimizer stayed near 7.75 ms. On E64 the corresponding changes were 23.25 to 19.58 ms, 34.32 to 29.77 ms and 6.82 to 6.84 ms. The 32K ratio for forward and backward together was about 1.21× on E64 and 1.15× on E128. Even a free optimizer would leave a substantial shortfall.

The E128 selector-only run reached 28.88 ms at 16K and 50.75 ms at 32K for NVFP4, between the original and fully optimized versions. The forward change accounts for almost all its gain. The second intervention accelerated both directions. At each size the full router changes reproduced all 524 training readings and five validation checkpoints in each format.

## What changed

In the [smaller batches](../front/README.md#preserving-the-original-training-trajectory), each four-block decoder routed 32,768 assignments per step. Increasing tokens exposed two expensive changes in dispatch. Both apply equally to MXFP8 and NVFP4.

1. With 128 experts, `native_warp_wide` switched to 128 threads for columns longer than 8,192 rows. At 32K each thread visits 256 scores, too many to cache, and the old kernel rereads them on each of eight radix passes. The E128 flat path now uses the 1,024-thread byte selector through 32,768 rows. It keeps up to 32 FP32 keys per thread and takes four passes. Packed and independent sequence routing are unchanged.
2. With eight column shards, 128 threads and four column groups, 16K and 32K require 256 and 512 values per lane. The `warp_cached` path fell back to a single loop for every lane in the reduction and the output pass. For these uniform 64- and 128-expert pools the new path unrolls the streaming reduction by 16 without reordering the FP32 additions. It distributes output writes across 32 or 64 times as many CTAs. The number of partial sums, workspace shape, saved states and iteration count stay fixed. The tuner keeps this option separate from `warp` and counts its write CTAs. The initial configuration and numerical policy stay unchanged.

At 32K, the NVFP4 E128 trace spent 9.09 ms per update on column quantiles and 9.55 ms on the two Sinkhorn column kernels. The E64 Sinkhorn column kernels consumed 9.48 ms. The unaligned BF16 GEMM for the tied head's weight gradient was much smaller at 1.29–1.31 ms per step. Times are medians of the summed durations of each named kernel over 12 verified graph replays per arm. Concurrent kernels can overlap.

The standalone five-round E128 initializer including row selection ran in 1.162 → 0.203 ms at 16K and 2.277 → 0.371 ms at 32K on GPU 1. Interleaved speedups were 5.73× and 6.14×. Three changed random inputs produced identical assignment IDs and expert loads. The GPU tests also cover ties, infinities, NaNs, tail rows, changed graph inputs and exact FP32 transport outputs and gradients.

## After the changes

[Original 32K trace](before.csv) · [32K trace with router and panels](after.csv)

| Named NVFP4 kernel times per update | E64 before → after | E128 before → after |
|---|---:|---:|
| All kernels with `routing_` in the name | 12.78 → 4.53 ms | 21.81 → 5.46 ms |
| Of which Sinkhorn columns | 9.48 → 1.22 ms | 9.55 → 1.42 ms |
| Of which QB column quantile | 0.49 → 0.49 ms | 9.09 → 0.87 ms |
| Expert token reductions | 3.06 → 2.34 ms | 1.23 → 0.83 ms |
| BF16 flash attention kernels | 4.32 → 4.33 ms | 3.28 → 3.28 ms |

Named routing kernels omit the router projection GEMMs and some compiler-generated pointwise work. Both traces reproduced the first 24 training readings per precision. Timing comparisons above use unprofiled runs. At 32K, clipping plus update costs 6.85 ms on E64 and 7.73 ms on E128. Excluding clipping and the optimizer, the measured forward-plus-backward ratios are only 1.234× and 1.170×. The next comparison should include the shared BF16 attention path, QK normalization and rotation, and gradient packing.

## Measurement contract

The [model recipe](../README.md) uses 512-token causal TinyStories windows, four blocks, shared H512 SiTU, BF16 SDPA, QK norm, FP32 RoPE tables and the original compiled QK path with the [FP32 embedding gradient](../front/exact/costs.csv). E64 runs on GPU 1 with D1024 and top-8. E128 runs on GPU 0 with D768 and top-4. Both run five-step Muon for expert and other hidden matrices and AdamW on the remaining parameters. Both low-precision formats cover the routed experts, shared SiTU and attention projections in both directions. Both pay for their own packing. NVFP4 uses the current optimizer-published weight maxima.

The two formats reuse the [earlier screen](../front/README.md#schedule-search) for their own model. The routed bank uses the same schedule as the smaller pool. This measures schedule transfer. This first measurement precedes the separate routed and output projection screens above.

Each process compares the two formats using 12 initial updates and 16 timed samples per format, each sample averaging 32 complete training updates. The four groups use ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps. A is MXFP8 on GPU 0 and NVFP4 on GPU 1. The precision ratio is the reciprocal median of per-group NVFP4/MXFP8 latencies. Reaching 1.30× requires every group to pass. Absolute throughput changes between routing implementations use sequential same-board runs. Compilation, capture, data staging and validation are outside the CUDA event timings. Phase medians come from separate captures. Allocation figures are incremental per arm and include a separate setup peak. They depend on capture order.

The harness matches initial weights, optimizer, seed 711, data, precision-specific schedules, sequence length and device. Each variant must reproduce every training loss, accuracy and pre-clip gradient norm and all five validation checks of its own precision at the same batch. Published weight maxima are checked against direct BF16 scans. These are throughput experiments. The batch sizes see different numbers of tokens over 524 steps and provide no evidence for equal convergence.

The layer measurements use synthetic inputs, independent FP32 output and gradient checks, fullgraph compilation and paired forward and backward graph replay. The routed bank uses fixed balanced assignments and current weight summaries. It includes combining outputs and differentiating routing weights. Router selection, shared SiTU and the optimizer are measured outside the routed bank. QKV excludes prenorm and RoPE. The isolated phase speedups and full model times have different boundaries.

## Reproduction

Run from the repository root on the same boards, with the local TinyStories byte array available. Use the Torch 2.15.0+cu132 and CuTe DSL 4.9 study environment. Set the GPU benchmarking skill's scripts directory in `PYTHONPATH` for the optional isolated initializer measurement. The original E128 and tall Sinkhorn configurations explicitly request their former fallback kernels on replay.

```bash
export PYTHONPATH="$PWD:$PYTHONPATH" OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
out=$(mktemp -d)
for gpu in 0 1; do
  export CUDA_VISIBLE_DEVICES=$gpu
  e=128
  if [[ $gpu == 1 ]]; then e=64; fi
  for n in 16 32; do
    base="$out/hpool${e}x$n"
    run=(python -m benchmarks.compare_situ_h128_batch "$e" "$((1024 * n))")
    "${run[@]}" "$base.json"
    if [[ $e == 128 ]]; then "${run[@]}" "${base}byte.json" --byte "$base.json"; fi
    "${run[@]}" "${base}stripe.json" --striped "$base.json"
    python -m benchmarks.profile_situ_h128_batch "$base.json" "$out/layers${e}x$n.json"
    if [[ $e == 64 || $n == 32 ]]; then
      python -m benchmarks.probe_situ_h128_panels "$base.json" "$out/panel${e}x$n.json"
      "${run[@]}" "${base}panel.json" --striped "$base.json" --panels "$out/panel${e}x$n.json"
    fi
    if [[ $e == 128 && $n == 32 ]]; then
      python -m benchmarks.probe_situ_h128_output "$base.json" "$out/oreview128.json"
    fi
  done
  nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$out/tr$e" python -m benchmarks.profile_situ_published_model "$base.json"
  nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$out/post$e" python -m benchmarks.profile_situ_published_model "${base}panel.json"
done
python -m benchmarks.report_situ_model_trace --split-gemm "$out/before.csv" "$out/tr64.sqlite" "$out/tr128.sqlite"
python -m benchmarks.report_situ_model_trace --split-gemm "$out/after.csv" "$out/post64.sqlite" "$out/post128.sqlite"
python -m benchmarks.compare_h128_columns "$out/columns.json"
python -m benchmarks.report_situ_h128_batch "$out"
```

Run `python -m benchmarks.report_situ_h128_batch` without arguments to audit the attached results and regenerate the CSV tables.
