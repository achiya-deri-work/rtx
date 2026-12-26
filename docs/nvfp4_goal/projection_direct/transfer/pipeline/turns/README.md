# D512 O projection at 4K with a smaller pack grid

Both HOME RTX 5090s chose the new producer on trial five of twelve. The [registered candidate](../../../../../../rtx/kernels/projection_warp.py) improved forward throughput by **1.33% and 1.35%** against the preceding NVFP4 schedule across eight distinct calls. All eight direct timing groups favored the new schedule. Single-call timing remains mixed and below the 1.35× MXFP8 target.

[Paired medians and tails](paired.csv) · [Schedule rankings](screens.csv) · [Alternating graph trace](nodes.csv) · [Runtime GPU 0](fixed0.json) · [Runtime GPU 1](fixed1.json)

## Registered schedule

Each forward packs fresh BF16 X of shape 4096 × 512 and W of shape 512 × 512. Both NVFP4 arms retain BF16 references, run 64 × 64 dW first and use cooperative dX. The dynamic MXFP8 control uses plan 1. A call includes each precision's packing and GEMM. The eight-call graphs use distinct inputs, weights, outputs, incoming gradients and result buffers. The optimizer and surrounding layers are outside this measurement.

| GPU | Calls | F vs MXFP8 | B vs MXFP8 | F+B vs MXFP8 | F groups ≥1.35× | F vs previous NVFP4 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 1.290× | 1.395× | 1.373× | 0/4 | 0.991× |
| 1 | 1 | 1.261× | 1.520× | 1.452× | 0/4 | 1.022× |
| 0 | 8 | 1.389× | 1.676× | 1.606× | 4/4 | 1.013× |
| 1 | 8 | 1.387× | 1.667× | 1.598× | 4/4 | 1.013× |

The comparisons against MXFP8 and against NVFP4 each have their own direct pairs. Compute speed as the reciprocal median of the four within-group candidate/control latency ratios. The pooled p50, p95 and p99 use 16 sample means per arm with 12 alternating forward and backward replays per sample. After warmup the four groups follow ABBABAAB, BAABABBA, BAABABBA and ABBABAAB, with four-second gaps. GPU 1 reverses assignments and capture order. Backward passed 1.20× MXFP8 in every group. The two NVFP4 arms have identical backward code.

## What changed

The [earlier packer](../warp_out/README.md) used 768 blocks with 12 warps each. Each warp packed 256 values. The new producer launches 1,792 four-warp blocks. The first 1,024 logical warps pack W and the other 6,144 pack the first three quarters of X. Warps 0 through 2,047 also pack the remaining quarter of X. All 9,216 jobs are covered once. The programmatic dependent launch allows the consumer to begin setup early. It waits for the pack before reading either operand. The consumer, 4/6 fitting and scale layouts are unchanged.

The [first screen](../../../../../../benchmarks/probe_projection_turns.py) measured 37 schedules including the control. The [second](../../../../../../benchmarks/probe_projection_residency.py) measured 49, varying grid size together with the consumer's reserved warps, stage count and stripe. Each used 16 randomized samples per schedule after four warmups. Each screen's forward ranking with backward traffic determined the schedule for a separate paired test at each depth. Eight-call winners reached 1.374–1.390× MXFP8 across the two rounds and boards. Single calls reached 1.276–1.319×. The 7,168-warp schedule with two reserved consumer warps beat the previous eight-call control in all four screens. The table above uses a new fixed comparison of that schedule through the runtime on both boards.

Only the experimental K512 forward tuner for M4096 N512 on SM120 with at least 128 SMs gets cache revision 9. The candidate shares the prior schedule's compiled GEMM. Cold tuning took 0.266 and 0.223 seconds for the extra trial. Repeated lookups took 2.33 and 2.35 ms with zero trials. The old schedule remains available. No backward tradeoff or public default change is required.

## Single-call diagnosis

[Nsight Systems on GPU 0](training0.csv) and [GPU 1](training1.csv) traced the actual alternating graphs with timing events. Entries are medians over 31 replays after the first switch. The outside time is the median per-replay difference between the forward event duration and the first pack start through GEMM completion. A positive overlap measures how much earlier the GEMM starts than the end of packing. Its duration includes any wait.

| GPU | Producer | Pack µs | Overlap µs | Forward kernel span µs | Outside span µs |
|---|---|---:|---:|---:|---:|
| 0 | Previous | 1.952 | 0.608 | 5.536 | 2.208 |
| 0 | New | 1.824 | 0.352 | 5.344 | 2.432 |
| 1 | Previous | 1.888 | 0.608 | 5.312 | 2.528 |
| 1 | New | 1.760 | 0.352 | 5.184 | 2.656 |

The pack time fell by 128 ns on each GPU. The time outside the kernel span absorbed the improvement in these traces. Tracing itself affects event timing. The unprofiled pairs remain the throughput test. The trace cannot identify a specific driver mechanism behind the gap. A repeat of small packing-only changes is unlikely to close it.

## Reproduce

Use an empty output directory, the HOME Torch 2.15 cu132 and CuTe DSL 4.9 environment and one idle GPU per process. The initial probes used the pre-registration sources recorded in their JSON. Always pair a screen with the exact source that generated it.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
for i in 0 1; do
  export CUDA_VISIBLE_DEVICES="$i"
  rev=()
  if [ "$i" = 1 ]; then rev=(--reverse); fi
  for name in turns residency; do
    python -P -m "benchmarks.probe_projection_$name" "$out/${name}screen$i.json" "${rev[@]}"
    python -P -m "benchmarks.probe_projection_$name" "$out/${name}pair$i.json" "${rev[@]}" --screen "$out/${name}screen$i.json"
  done
  python -P -m benchmarks.compare_projection_turns "$out/fixed$i.json" "${rev[@]}"
  nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
    -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$out/training$i" \
    python -P -m benchmarks.trace_projection_turns "$out/training$i.json" "${rev[@]}"
  python -P -m benchmarks.trace_projection_turns "$out/training$i.json" --export
done
python -P -c 'import sys, pathlib; from benchmarks.report_projection_turns import rebuild; p = pathlib.Path(sys.argv[1]); rebuild(p, p)' "$out"
python -P -m pytest -q tests/test_projection_bf16.py tests/test_projection_pipeline.py tests/test_projection_integration.py
```

Torch 2.14.1 and 2.15 passed the packed-byte and compiled replay tests, including both streams, all nonnegative finite BF16 magnitudes with signed patterns, changing graph inputs, gradients and RNG progression. Torch 2.15 also passed the activation checkpoint and phase tuning integration tests. These results cover an isolated projection. The [model scorecard](../../../../bidi_active.csv) predates this kernel change.
