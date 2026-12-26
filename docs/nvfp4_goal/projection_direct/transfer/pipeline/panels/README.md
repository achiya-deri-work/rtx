# D512 O at 4K · warp layout and graph boundaries

**Keep the [registered producer and store](../turns/README.md).** The 1.35× single-call forward target remains open. Both boards sustained 1.390× over dynamic MXFP8 across eight independent calls. The forward work is identical across the graph boundary tests. The relative timing changes when the caller records each phase separately.

[Screen rankings](screens.csv) · [Held-out phase medians and tails](paired.csv) · [Whole replay medians and tails](cadence.csv) · [GPU spans](spans.csv) · [GPU 0 nodes](trace0.csv) · [GPU 1 nodes](trace1.csv)

## Training replays

Each call consumes fresh BF16 activations [4096,512] and weights [512,512], including packing. NVFP4 uses the registered 7,168-warp producer, BF16 references for backward, 64×64 dW first and cooperative dX. MXFP8 uses dynamic plan 1. The following rows are the separately paired incumbent controls. Both arms use the same tensors, warmup protocol and timing events. The experiment excludes the optimizer and surrounding layers.

| HOME RTX 5090 | Calls | MX F µs | NV F µs | F | B | F+B | F groups ≥1.35× |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 10.061 | 7.588 | 1.323× | 1.410× | 1.387× | 0/4 |
| 1 | 1 | 9.893 | 7.527 | 1.323× | 1.531× | 1.476× | 0/4 |
| 0 | 8 | 9.547 | 6.859 | 1.390× | 1.674× | 1.605× | 4/4 |
| 1 | 8 | 9.255 | 6.652 | 1.390× | 1.673× | 1.605× | 4/4 |

The [32-schedule screen](../../../../../../benchmarks/probe_projection_panels.py) varied the MMA layout (4×2, 2×4, 4×4 or 8×2 warps), two to four K128 stages, disjoint or two-slot BF16 exchange and scalar or packed FP32 scaling. The two-slot exchange uses a warp barrier before reusing each slot. All schedules matched the incumbent output, dX, dW and RNG advancement at both depths on two changed inputs. Ranking used 16 randomized samples after four warmups with backward between calls.

GPU 0 selected 4×2 warps, four stages and paired multiplies for one call. GPU 1 selected 8×2 warps, two stages and scalar multiplies. Both used two exchange slots. In new direct comparisons the winners reached **0.962× and 0.993×** against the incumbent and 1.274× and 1.315× against MXFP8. At eight calls GPU 0 picked the incumbent itself. GPU 1 picked a smaller exchange ring and reached 0.996× the incumbent. The runtime portfolio is unchanged.

The held-out test checks four fresh seeds and uses four groups in ABBABAAB, BAABABBA, BAABABBA, ABBABAAB order with four-second gaps and reversed assignments on GPU 1. Each sample averages 12 forward/backward replay pairs. Speedup is the reciprocal median of four group latency ratios. Times are pooled medians per call. The p95 and p99 columns describe 16 sample means per arm.

## Same kernels with different launch boundaries

A [second test](../../../../../../benchmarks/trace_projection_joint.py) times one projection and its gradients from outside 32 replays. The same compiled operator is captured twice per precision. Split replay with three markers per call, split replay without markers and joint replay rotate within each sample. Each mode resets the CUDA generator before the batch. Both captures produced byte-identical outputs and gradients and identical RNG advancement within each precision on three draws. Peak live allocation was 51.27 MiB per process with zero live growth across measurement.

| GPU | Capture | MXFP8 µs | NVFP4 µs | F+B speedup |
|---|---|---:|---:|---:|
| 0 | Split with events | 45.489 | 33.105 | 1.373× |
| 0 | Split | 45.065 | 29.450 | 1.533× |
| 0 | Joint | 43.028 | 26.735 | 1.610× |
| 1 | Split with events | 44.546 | 30.908 | 1.442× |
| 1 | Split | 43.022 | 26.671 | 1.613× |
| 1 | Joint | 40.973 | 26.689 | 1.535× |

Removing the per-call markers reduced the measured NVFP4 interval by 3.65 and 4.24 µs. Combining the two unmarked graphs saved another 2.71 µs on GPU 0 and was flat on GPU 1. A training step captured as one graph already avoids the split. These numbers cannot be credited as a kernel change or a separate forward pass.

Nsight Systems captured a separate process on each GPU. Medians exclude the first replay after each switch. In split replay with events, NVFP4 packing through GEMM completion took 5.376 and 5.216 µs. The interval from GEMM completion to the first backward graph kernel was 6.144 and 6.304 µs. Both traces contained two one-block PyTorch 64-bit integer fills outside the backward graph in that interval, totaling 0.928 and 0.864 µs. In joint capture the fills ran before forward, and the forward-to-backward interval was 0.288 and 0.256 µs. MXFP8 showed no such fills. The traces establish ordering. They cannot identify which state was filled or explain the entire interval. Use unprofiled comparisons for speed claims.

## Reproduce

From the repository root use the HOME Torch 2.15 cu132 and CuTe 4.9 environment. Set `out` to an empty directory and run on idle GPUs. Each command leaves its original record intact. Use a new output directory for a repeat.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
export CUDA_HOME=/usr/local/cuda-13.2
export PATH="$CUDA_HOME/bin:$PATH"
out=$(mktemp -d)
for i in 0 1; do
  export CUDA_VISIBLE_DEVICES="$i"
  rev=()
  if [ "$i" = 1 ]; then rev=(--reverse); fi
  python -P -m benchmarks.probe_projection_panels "$out/screen$i.json" "${rev[@]}"
  python -P -m benchmarks.probe_projection_panels "$out/pair$i.json" "${rev[@]}" --screen "$out/screen$i.json"
  python -P -m benchmarks.trace_projection_joint "$out/cadence$i.json" "${rev[@]}"
  nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
    -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$out/trace$i" \
    python -P -m benchmarks.trace_projection_joint "$out/trace$i.json" --trace "${rev[@]}"
done
python -P -m benchmarks.report_projection_panels "$out"
python -P -m pytest -q tests/test_projection_panels.py
```

The archived raw JSON and extracted CSVs support offline report regeneration. The local profiler reports and SQLite databases are in `/tmp/rtx-nv-goal.xkgTC1di/panels` on HOME and can be recreated with the commands above.
