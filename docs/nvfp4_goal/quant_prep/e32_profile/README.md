# E32 backward after the forward packing search

The [published-summary comparison](../published/README.md) compiled the ordinary backward graph. The [earlier E32 experiment](../../directional/writeback/transfer/finish/backward/gate/floor/README.md) also installed specialized backward passes. Applying those same passes to the published-summary forward recovers almost the entire backward difference on both RTX 5090s. **The 8K backward target passes. The 4K target still needs 9.2–9.6 µs.**

## Controlled comparison

One D512 SiTU layer, 32 H128 experts, top four, 512 or 1,024 slots per expert, supplied routes, FP32 upstream gradient, full MXFP8 control. Both GPUs ran AdamW with the same [GPU 1 forward choices](../published/search1.json) for the published arms. This holds optimizer and schedule constant across boards. The earlier table used Muon on GPU 1 and serial preparation at 4K on GPU 0.

| Tokens | GPU | Generic B µs | Seed rewrite B µs | Also parallel dY B µs | Full E32 B µs | Earlier prepared B µs | MX B µs | Full E32 B vs MX |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 0 | 86.14 | 84.12 | — | 73.88 | 73.86 | 87.34 | 1.182× |
| 4,096 | 1 | 84.08 | 82.14 | — | 72.16 | 72.44 | 84.51 | 1.171× |
| 8,192 | 0 | 150.59 | 144.08 | 141.94 | 128.82 | 129.48 | 179.52 | 1.394× |
| 8,192 | 1 | 145.38 | 141.51 | 139.02 | 126.13 | 126.59 | 180.81 | 1.434× |

| Tokens | GPU | Full E32 F vs MX | F+B vs MX | Layer update vs MX | F+B vs generic NV | Layer update vs generic NV |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 0 | 1.209× | 1.193× | 1.096× | 1.104× | 1.054× |
| 4,096 | 1 | 1.207× | 1.184× | 1.098× | 1.105× | 1.051× |
| 8,192 | 0 | 1.256× | 1.345× | 1.215× | 1.104× | 1.042× |
| 8,192 | 1 | 1.270× | 1.374× | 1.231× | 1.101× | 1.042× |

The generic graph (`published`) packs both weight orientations in forward from current BF16 weights and optimizer-published peaks. `seeded` reconstructs rounding draws inside the operand kernels, saving 4.5 or 9 MiB of FP32 random output. `parallel` also reads FP32 dY on two streams at 8K. `transplant` applies the full E32 schedule to the same published path, including its own two-stream dY, fused RNG and scaling, tiled products, and overlap. `prepared` uses the earlier optimizer-prepared directional operands and its own weight recipe. Only the first four share the same weight path.

## Where time went

Nsight Systems measured these intervals in µs on GPU 1. Each interval runs between successive median node starts, ending at the median graph span. Overlapping work counts once. The middle boundary is the start of the SiTU and route derivative. The last boundary is the first gate/up gradient GEMM.

| Tokens | Schedule | Start through dY and sign preparation | Down factors and operand packing to first GEMM | First GEMM to derivative | Derivative and gate/up operand prep | Gate/up products and reduction | B graph span |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4,096 | Generic | 20.0 | 7.2 | 10.8 | 21.2 | 18.2 | 77.5 |
| 4,096 | Full E32 | 15.3 | 8.5 | 6.2 | 22.5 | 14.7 | 67.1 |
| 8,192 | Generic | 38.9 | 12.1 | 15.5 | 39.7 | 30.6 | 136.7 |
| 8,192 | Full E32 | 27.7 | 13.5 | 9.9 | 42.6 | 24.3 | 118.0 |

Three changes account for the recovery. The dY row scatter and signed token-axis transform can run concurrently. Starting the hidden gradient first lets the down weight gradient overlap it and the derivative. At the tail, dX and gate/up dW start within 0.3 µs of each other and the reduction can start before dW finishes. Some kernels take longer individually while sharing the device.

**Why 4K is harder.** The four generic NVFP4 products take 24.0 µs versus 32.8 µs for MXFP8, a savings of only 8.8 µs. The remaining in-graph work costs 53.4 versus 48.9 µs, and graph setup further narrows that lead. MXFP8's large routed preparation kernel drops from 66.8 to 24.7 µs as tokens halve. Its measured L2 traffic drops from 250 to 121 MB. That combination makes the 4K control particularly competitive. The 4K change in cache behavior was not isolated experimentally.

Compute counters on GPU 0 show 128–170 CTAs, 168 registers per thread, 10–17% occupancy and 13–26% tensor activity for the four generic 4K NVFP4 products. The two smallest grids launch 128 CTAs on 170 SMs. At 8K the row scatter reaches 66% DRAM throughput with 79% long-scoreboard stalls per active warp. Gate/up operand preparation reaches 71% SM throughput with 37% DRAM throughput. A single bandwidth explanation does not fit all three stages.

The largest remaining 4K interval after restoring overlap is the 22.5 µs derivative and operand preparation chain. At 8K forward, the gate/up GEMM starts 22.4 µs into a 66.0 µs graph. The late down pack already finishes before gate/up. Reducing the initial scan, scatter and pack is a more direct forward target than more late-pack overlap.

## Evidence and reproduction

[Timings and percentiles](timings.csv) · [GPU 0](gpu0.json) · [GPU 1](gpu1.json) · [Graph nodes and counters](nodes.csv) · [Counter run checks](counter_checks.json)

Torch 2.15.0+cu132. Timings are CUDA events before profiler capture. Each arm has four warmup batches followed by 24 observations of eight updates, with restored weights and optimizer state per batch, rotating and reversing order. GPU 0 reversed construction order. Ratios divide phase medians. F+B sums the two times within each observation. Update includes clipping and AdamW. Router, shared expert and trainer are excluded. The full E32 arm matched generic outputs, all gradients, parameters, optimizer state, clipping norm, peaks and RNG over three updates with changing data and routes on each board and shape. This is an isolated benchmark, with no public dispatch or convergence change.

Systems spans cover 24 replays from first to last graph node, excluding graph launch and external RNG setup. Compute used separate kernel replays with uncontrolled caches and clocks. The counter join uses kernel identity, block count, threads, registers and occurrence order. Counters apply only to generic published and MX. Percent metrics follow [the shared definitions](../../../../benchmarks/sparse_stack_report.py). Read, write and L2 counts are bytes.

Run from the repository root with Torch 2.15, CUDA and Nsight tools on PATH. Use an empty output directory.

```bash
driver=benchmarks.profile_situ_e32_paths
CUDA_VISIBLE_DEVICES=0 python -m "$driver" gpu0.json --timing --arms mx transplant prepared parallel seeded published --ids 5 0
CUDA_VISIBLE_DEVICES=1 nsys profile -o paths -t cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node --export=sqlite python -m "$driver" gpu1.json
metrics=$(python -c 'from benchmarks.report_situ_backward import METRICS, EXTRA; print(",".join((METRICS | EXTRA).values()))')
CUDA_VISIBLE_DEVICES=0 ncu --profile-from-start off --replay-mode kernel --cache-control none --clock-control none --graph-profiling node --metrics "$metrics" -o counts python -m "$driver" counter_checks.json --counters --arms published mx
ncu -i counts.ncu-rep --csv --page raw --print-units base > counts.csv
python -m benchmarks.report_situ_e32_paths paths.sqlite counts.csv nodes.csv
```
