# What limits RTX_FA4 training on the RTX 5070 Laptop

The December 1, 2026 sweep profiles the public RTX_FA4 BF16 forward and all three input gradients for the 25 ordinary attention workloads. It uses the published source `a93f878cd1b0b25a`, Torch 2.15.0+cu132, Nsight Systems 2025.6.3 and Nsight Compute 2026.1.1. External FA2 and FA4 timings are available in the [release scorecard](fa4_ordinary_training_goal.md) and [historical comparison](fa4_training_speed_history.md).

## What holds training back

- **2K causal.** Backward preparation, scratch initialization and gradient conversion occupy 8.8–13.4% of the whole graph outside the main kernels. Those helpers run at 90–94% of peak DRAM throughput. The D64 traces spend 225 µs on preprocessing and another 130–155 µs converting gradients. D128 already folds conversion into backward, leaving 481–500 µs in preprocessing. The main backward kernels issue 5–10% more BF16 arithmetic than the visible pairs require. B16 2K causal MHA128 also generates 164.5 MiB of thread-local traffic in forward and 107.9 MiB in main backward. Reducing scratch traffic is the first experiment across all four. A register-lifetime or tile-layout experiment is also justified on MHA128. Compare whole training, since one kernel can absorb work removed from another.
- **2K bidirectional.** The main backward kernel keeps the tensor pipe active 91–93% of elapsed cycles and issues just 1–2% excess BF16 work. Exposed helpers consume 7.3–8.2% of the graph. The math kernels already obtain substantial cache reuse. The larger visible opportunity is reducing the bytes cleared and converted each replay.
- **4K packed.** Bidirectional GQA64 exposes 3.57% helper time. Its main backward reaches 93.78% tensor-pipe activity with 1.6% excess tensor work. Causal MHA64 and GQA128 expose 6.74% and 9.51% helper time. The latter performs two explicit device clears totaling 100.25 MiB per training replay, consuming 282 µs out of a 28.61 ms traced graph. Eliminating those two clears alone could recover roughly 1% at these timings.
- **8K causal.** Main backward keeps the tensor pipe active 93–96% of elapsed cycles, uses 8–11% of peak DRAM throughput and issues about 3% excess tensor arithmetic. Exposed helpers still consume 4.5–7.0% of training. That makes scratch and gradient handling a better first experiment than changing the main kernel's K/V load pipeline.
- **8K bidirectional and 4K bidirectional MHA128.** These five workloads already qualified by useful BF16 capacity. The 8K backward kernels issue within about 0.1% of useful BF16 work, with 93.9–95.8% tensor-pipe activity. Exposed helpers take at most 1.5% of training. The 4K MHA128 graph processes eight groups of one head each. It overlaps helpers with the main kernels for 3.04% of wall time and exposes only 0.29%. More overlap has very little exposed time left to recover there.
- **Short workloads.** The packed 129/257 causal case issues 1.48× useful BF16 operations in forward and 1.68× in backward. The detector forward and backward grids contain 0.67 and 0.89 full GPU waves. Dense 257 issues 1.40× useful work in both phases. These measurements are consistent with partial tiles and short grids leaving arithmetic capacity unused. The skewed 1/1,024 case is different: it issues about 1.07× useful backward work but reaches 67% tensor-pipe activity. A length-aware schedule is a candidate for a controlled experiment. These four short workloads already qualify on speed.

**Dense B1 causal GQA128 at 1,536 tokens** spends 69.6% of training in main backward. That kernel achieves 80.0% tensor-pipe activity, 10.3% active-warp occupancy and 8.4% of peak DRAM bandwidth. The L2 sector hit rate is 99.2%. Fixed-latency dependencies account for 26.0% of active warp cycles. The evidence favors testing latency hiding in backward over increasing external bandwidth.

All 100 graph replays were free of explicit host/device copies. Four workloads issued device memsets. The largest individual operation was a 50.125 MiB clear on 4K causal GQA128. All 25 cases passed the FP32 checks on the profiling inputs, with maximum relative L2 error 0.00253 across output and gradients.

The barrier and instruction dependency counters in the tables measure the fraction of active warps in a given scheduler state. Many warps can wait while other warps keep the tensor pipe busy. Those percentages cannot be added to wall time. Fused softmax, exponentiation and individual barrier instructions would need a targeted source-level experiment to assign a causal time cost.

## Capture and reproduction

Each case uses its frozen lengths, layout, mask, head grouping and seed. The driver checks the result and all three gradients against the benchmark's independent FP32 oracle before both captures. Compilation, input creation, oracle execution and five warmup replays finish before capture starts. Systems traces four complete training graph replays in a fresh process. Compute captures the nodes of one training replay in a separate process. The analysis reconciles the kernel multiset in both profilers with the CUDA graph. Its interval accounting measures wall time when only helpers are running and accounts for concurrent streams.

With the supported Python/CUDA stack active and the NVIDIA tools on PATH, run the following from the repository root using a fresh output directory.

```bash
bash benchmarks/profile_fa4_sweep.sh . /tmp/rtx-fa4-profiler-run
python benchmarks/analyze_fa4_profiles.py /tmp/rtx-fa4-profiler-run /tmp/rtx-fa4-profile-summary.json
```

The [raw capture bundle](fa4_ordinary_5070/workload_profiles_5070.tar.gz) contains the two native reports per workload, SQLite and CSV exports, oracle checks and run metadata. The [machine-readable summary](fa4_ordinary_5070/workload_profiles_5070.json) contains per-replay shares, per-symbol times and per-node counters including thread-local traffic, registers, occupancy and warp-stall counters. The elapsed times below are diagnostic trace spans with unmanaged GPU clocks. Use the separate paired timing receipts for speed comparisons.

## Training graph timing

| Workload | Trace span (ms) | Kernels | Forward | Main backward | Exposed helpers | Gaps | Overlapped helpers¹ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense B2 257 bidi MHA64 | 0.045 | 4 | 22.8% | 69.1% | 6.8% | 1.3% | 0.0% |
| Dense B1 1,536 causal GQA128 | 0.421 | 6 | 25.7% | 69.6% | 4.4% | 0.3% | 0.0% |
| Packed B2 detector bidi MHA64 | 0.029 | 4 | 34.0% | 53.2% | 11.1% | 1.7% | 0.0% |
| Packed B2 129/257 causal GQA128 | 0.050 | 4 | 25.1% | 63.1% | 10.4% | 1.0% | 0.0% |
| Packed B2 1/1,024 causal GQA128 | 0.227 | 4 | 26.1% | 68.7% | 5.0% | 0.2% | 0.0% |
| B16 2K bidi MHA64 | 4.936 | 4 | 26.6% | 66.2% | 7.3% | 0.0% | 0.0% |
| B16 2K bidi MHA128 | 9.814 | 4 | 26.2% | 66.0% | 7.8% | 0.0% | 0.0% |
| B16 2K bidi GQA64 | 4.727 | 4 | 26.1% | 66.1% | 7.7% | 0.0% | 0.0% |
| B16 2K bidi GQA128 | 10.155 | 4 | 25.6% | 66.5% | 8.2% | 0.0% | 0.0% |
| B16 2K causal MHA64 | 2.838 | 4 | 25.3% | 61.3% | 13.4% | 0.0% | 0.0% |
| B16 2K causal MHA128 | 5.502 | 4 | 25.7% | 65.5% | 8.8% | 0.0% | 0.0% |
| B16 2K causal GQA64 | 2.778 | 5 | 24.3% | 62.9% | 12.8% | 0.0% | 0.0% |
| B16 2K causal GQA128 | 5.601 | 5 | 24.7% | 66.4% | 9.0% | 0.0% | 0.0% |
| B16 8K bidi MHA64 | 14.553 | 4 | 28.1% | 70.4% | 1.5% | 0.0% | 0.0% |
| B16 8K bidi MHA128 | 29.864 | 14 | 28.0% | 70.9% | 1.1% | 0.0% | 0.4% |
| B16 8K bidi GQA64 | 14.392 | 4 | 28.2% | 70.6% | 1.2% | 0.0% | 0.0% |
| B16 8K bidi GQA128 | 29.066 | 3 | 28.1% | 71.9% | 0.0% | 0.0% | 0.0% |
| B16 8K causal MHA64 | 8.019 | 4 | 27.1% | 68.5% | 4.5% | 0.0% | 0.0% |
| B16 8K causal MHA128 | 15.683 | 4 | 28.0% | 67.1% | 5.2% | 0.0% | 0.0% |
| B16 8K causal GQA64 | 7.895 | 6 | 26.1% | 67.8% | 6.3% | 0.0% | 0.0% |
| B16 8K causal GQA128 | 16.637 | 6 | 27.0% | 66.0% | 7.0% | 0.0% | 0.0% |
| B16 4K bidi MHA128 | 51.201 | 26 | 28.2% | 71.5% | 0.3% | 0.0% | 3.0% |
| B16 4K bidi GQA64 | 27.007 | 4 | 27.1% | 69.3% | 3.6% | 0.0% | 0.0% |
| B16 4K causal MHA64 | 13.655 | 4 | 26.5% | 66.6% | 6.7% | 0.0% | 0.0% |
| B16 4K causal GQA128 | 28.610 | 6 | 26.1% | 64.2% | 9.5% | 0.0% | 0.0% |

¹ Overlapped helper time is already included in the main-kernel shares. Each value is the median of four individual replay percentages. Trace span runs from the start of the first GPU activity to the end of the last. Gaps cover time with no GPU activity inside that span.

## Main backward hardware measurements

| Workload | Issued / useful BF16 ops | Tensor pipe active | DRAM peak | L2 peak | L2 sector hit | DRAM read MiB | DRAM write MiB | L2 request MiB | Barrier stall | Long scoreboard stall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense B2 257 bidi MHA64 | 1.395× | 59.5% | 0.1% | 32.3% | 99.6% | 0.0 | 0.0 | 13 | 5.4% | 3.3% |
| Dense B1 1,536 causal GQA128 | 1.041× | 80.0% | 8.4% | 50.8% | 99.2% | 7.6 | 0.0 | 170 | 16.2% | 2.5% |
| Packed B2 detector bidi MHA64 | 1.211× | 48.3% | 0.3% | 32.1% | 99.1% | 0.0 | 0.0 | 7 | 11.2% | 8.6% |
| Packed B2 129/257 causal GQA128 | 1.676× | 42.5% | 0.2% | 55.4% | 99.4% | 0.0 | 0.0 | 18 | 3.3% | 10.1% |
| Packed B2 1/1,024 causal GQA128 | 1.065× | 67.1% | 7.0% | 45.2% | 99.9% | 4.2 | 0.0 | 81 | 4.7% | 5.6% |
| B16 2K bidi MHA64 | 1.020× | 91.7% | 20.9% | 27.8% | 84.5% | 120.4 | 69.0 | 1042 | 18.9% | 1.4% |
| B16 2K bidi MHA128 | 1.014× | 93.3% | 18.2% | 50.8% | 84.0% | 244.0 | 148.7 | 2035 | 19.2% | 1.4% |
| B16 2K bidi GQA64 | 1.020× | 92.2% | 11.5% | 26.7% | 89.7% | 88.9 | 38.4 | 968 | 21.0% | 1.1% |
| B16 2K bidi GQA128 | 1.014× | 91.5% | 12.3% | 26.6% | 89.4% | 182.7 | 88.4 | 1913 | 20.1% | 1.1% |
| B16 2K causal MHA64 | 1.101× | 90.6% | 29.9% | 48.3% | 72.3% | 119.8 | 67.9 | 580 | 21.5% | 1.9% |
| B16 2K causal MHA128 | 1.046× | 84.1% | 34.4% | 29.3% | 72.9% | 241.7 | 188.6 | 1329 | 19.2% | 3.5% |
| B16 2K causal GQA64 | 1.101× | 91.3% | 20.6% | 45.3% | 80.8% | 88.7 | 38.4 | 520 | 22.9% | 1.2% |
| B16 2K causal GQA128 | 1.073× | 85.6% | 24.3% | 26.4% | 78.7% | 185.7 | 145.9 | 1161 | 20.4% | 2.7% |
| B16 8K bidi MHA64 | 1.001× | 95.8% | 4.2% | 27.4% | 95.5% | 82.3 | 67.7 | 2987 | 18.1% | 0.7% |
| B16 8K bidi MHA128 | 1.001× | 95.5% | 3.8% | 27.2% | 95.5% | 161.7 | 110.5 | 5905 | 20.1% | 1.0% |
| B16 8K bidi GQA64 | 1.001× | 95.4% | 3.0% | 26.9% | 97.4% | 56.6 | 51.5 | 2916 | 16.2% | 0.5% |
| B16 8K bidi GQA128 | 1.001× | 93.9% | 8.3% | 28.4% | 92.4% | 352.2 | 281.1 | 6456 | 16.8% | 2.2% |
| B16 8K causal MHA64 | 1.029× | 94.3% | 11.0% | 27.3% | 89.7% | 121.6 | 68.1 | 1575 | 17.5% | 1.0% |
| B16 8K causal MHA128 | 1.028× | 94.4% | 10.4% | 27.3% | 89.6% | 242.2 | 147.8 | 3112 | 20.9% | 1.1% |
| B16 8K causal GQA64 | 1.029× | 93.2% | 8.5% | 27.6% | 92.8% | 111.8 | 49.7 | 1554 | 15.1% | 0.6% |
| B16 8K causal GQA128 | 1.028× | 96.0% | 9.6% | 29.6% | 93.0% | 222.2 | 134.8 | 3193 | 17.5% | 1.0% |
| B16 4K bidi MHA128 | 1.013× | 95.0% | 5.6% | 27.1% | 93.8% | 387.1 | 282.5 | 10214 | 19.0% | 1.1% |
| B16 4K bidi GQA64 | 1.016× | 93.8% | 7.0% | 26.5% | 95.1% | 220.4 | 111.2 | 5019 | 16.3% | 0.5% |
| B16 4K causal MHA64 | 1.050× | 93.5% | 14.2% | 27.3% | 86.0% | 292.0 | 180.1 | 2782 | 17.5% | 1.1% |
| B16 4K causal GQA128 | 1.045× | 93.9% | 17.2% | 50.2% | 90.0% | 534.2 | 295.2 | 5390 | 21.0% | 0.9% |

## Forward hardware measurements

| Workload | Issued / useful BF16 ops | Tensor pipe active | DRAM peak | L2 peak | L2 sector hit | DRAM read MiB | DRAM write MiB | L2 request MiB | Barrier stall | Long scoreboard stall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense B2 257 bidi MHA64 | 1.395× | 65.0% | 0.3% | 40.5% | 99.6% | 0.0 | 0.0 | 12 | 2.1% | 13.1% |
| Dense B1 1,536 causal GQA128 | 1.041× | 86.0% | 8.8% | 30.6% | 99.7% | 3.6 | 0.0 | 87 | 1.1% | 2.9% |
| Packed B2 detector bidi MHA64 | 1.304× | 31.0% | 0.7% | 12.3% | 97.2% | 0.0 | 0.0 | 3 | 1.1% | 7.7% |
| Packed B2 129/257 causal GQA128 | 1.479× | 35.5% | 1.1% | 16.1% | 96.2% | 0.1 | 0.0 | 6 | 1.3% | 9.1% |
| Packed B2 1/1,024 causal GQA128 | 1.063× | 70.7% | 10.8% | 25.1% | 99.3% | 2.4 | 0.0 | 40 | 1.3% | 3.9% |
| B16 2K bidi MHA64 | 1.045× | 94.7% | 15.7% | 15.7% | 84.2% | 58.1 | 12.7 | 508 | 0.9% | 2.1% |
| B16 2K bidi MHA128 | 1.022× | 95.0% | 17.4% | 55.4% | 91.6% | 119.3 | 32.7 | 1910 | 1.1% | 2.7% |
| B16 2K bidi GQA64 | 1.017× | 94.7% | 7.8% | 15.7% | 89.8% | 27.0 | 8.0 | 495 | 0.8% | 2.3% |
| B16 2K bidi GQA128 | 1.014× | 96.0% | 10.2% | 30.9% | 94.7% | 58.9 | 27.9 | 1893 | 0.7% | 2.5% |
| B16 2K causal MHA64 | 1.156× | 93.0% | 27.2% | 16.3% | 73.1% | 58.1 | 12.6 | 299 | 1.2% | 2.9% |
| B16 2K causal MHA128 | 1.067× | 88.7% | 37.0% | 31.2% | 85.5% | 119.5 | 32.6 | 1105 | 0.9% | 4.8% |
| B16 2K causal GQA64 | 1.056× | 92.5% | 13.8% | 16.3% | 81.7% | 26.8 | 8.0 | 277 | 1.3% | 3.0% |
| B16 2K causal GQA128 | 1.050× | 90.8% | 22.7% | 30.9% | 90.3% | 59.7 | 29.2 | 1049 | 1.1% | 4.7% |
| B16 8K bidi MHA64 | 1.001× | 96.9% | 5.1% | 15.3% | 94.4% | 60.8 | 12.6 | 1466 | 0.3% | 1.7% |
| B16 8K bidi MHA128 | 1.000× | 97.0% | 5.3% | 30.4% | 97.2% | 120.2 | 32.4 | 5778 | 0.3% | 2.0% |
| B16 8K bidi GQA64 | 1.000× | 96.8% | 2.7% | 15.3% | 96.5% | 30.1 | 8.8 | 1465 | 0.3% | 1.7% |
| B16 8K bidi GQA128 | 1.000× | 96.1% | 3.3% | 27.6% | 96.6% | 58.6 | 27.8 | 2928 | 0.1% | 1.6% |
| B16 8K causal MHA64 | 1.029× | 96.7% | 10.2% | 15.6% | 89.6% | 58.6 | 12.4 | 774 | 0.4% | 2.0% |
| B16 8K causal MHA128 | 1.029× | 91.0% | 11.6% | 16.7% | 89.9% | 134.2 | 33.2 | 1737 | 0.1% | 1.7% |
| B16 8K causal GQA64 | 1.014× | 96.4% | 5.0% | 27.4% | 93.4% | 26.5 | 7.6 | 763 | 0.4% | 1.9% |
| B16 8K causal GQA128 | 1.014× | 92.8% | 6.4% | 15.9% | 93.7% | 59.2 | 28.8 | 1594 | 0.2% | 1.8% |
| B16 4K bidi MHA128 | 1.010× | 96.7% | 8.5% | 30.5% | 96.1% | 291.3 | 90.4 | 9926 | 0.5% | 2.1% |
| B16 4K bidi GQA64 | 1.008× | 96.2% | 4.8% | 15.4% | 95.2% | 71.2 | 37.0 | 2523 | 0.4% | 1.8% |
| B16 4K causal MHA64 | 1.061× | 96.7% | 15.6% | 16.0% | 85.9% | 144.4 | 41.1 | 1375 | 0.6% | 2.0% |
| B16 4K causal GQA128 | 1.025× | 91.6% | 9.7% | 16.1% | 91.3% | 145.0 | 86.9 | 2799 | 0.3% | 2.1% |

DRAM and L2 peak columns use the Nsight sustained-throughput metrics. Rates for a phase with several kernels are kernel-duration-weighted averages. Bytes and issued operations are summed. Barrier and long-scoreboard samples measure warp states. Kernel replay can change cache residency, clocks and inter-stream overlap. Near-zero reads on small hot inputs describe this replay condition. L2 request traffic includes repeated accesses. These aggregate metrics cannot identify reuse of a specific Q, K or V tile.

## Thread-local and helper traffic

| Workload | Forward local MiB | Main backward local MiB | Helper DRAM peak | Helper DRAM read MiB | Helper DRAM write MiB |
|---|---:|---:|---:|---:|---:|
| Dense B2 257 bidi MHA64 | 0.0 | 0.0 | 25.4% | 1.0 | 0.0 |
| Dense B1 1,536 causal GQA128 | 14.5 | 0.3 | 71.9% | 12.4 | 0.0 |
| Packed B2 detector bidi MHA64 | 0.0 | 0.0 | 0.6% | 0.0 | 0.0 |
| Packed B2 129/257 causal GQA128 | 0.8 | 0.0 | 26.5% | 1.5 | 0.0 |
| Packed B2 1/1,024 causal GQA128 | 2.1 | 0.0 | 73.8% | 9.6 | 0.0 |
| B16 2K bidi MHA64 | 0.0 | 67.8 | 91.8% | 81.1 | 24.6 |
| B16 2K bidi MHA128 | 2.5 | 0.0 | 89.9% | 161.1 | 84.8 |
| B16 2K bidi GQA64 | 0.0 | 0.0 | 91.4% | 81.1 | 23.5 |
| B16 2K bidi GQA128 | 0.0 | 0.2 | 90.7% | 161.3 | 84.1 |
| B16 2K causal MHA64 | 0.0 | 0.0 | 93.7% | 80.9 | 25.7 |
| B16 2K causal MHA128 | 164.5 | 107.9 | 90.3% | 80.7 | 62.7 |
| B16 2K causal GQA64 | 0.0 | 0.0 | 92.9% | 81.0 | 25.2 |
| B16 2K causal GQA128 | 42.4 | 10.8 | 89.6% | 80.7 | 64.1 |
| B16 8K bidi MHA64 | 0.0 | 125.6 | 92.7% | 80.6 | 2.7 |
| B16 8K bidi MHA128 | 2.5 | 0.0 | 88.2% | 161.0 | 0.1 |
| B16 8K bidi GQA64 | 0.0 | 4.5 | 93.3% | 80.6 | 2.1 |
| B16 8K bidi GQA128 | 0.0 | 714.1 | 0.3% | 0.0 | 0.0 |
| B16 8K causal MHA64 | 0.0 | 282.2 | 92.8% | 80.9 | 25.4 |
| B16 8K causal MHA128 | 487.2 | 0.0 | 91.0% | 160.9 | 83.4 |
| B16 8K causal GQA64 | 0.0 | 9.6 | 89.4% | 101.3 | 25.4 |
| B16 8K causal GQA128 | 132.5 | 0.0 | 88.7% | 201.5 | 82.9 |
| B16 4K bidi MHA128 | 6.0 | 0.0 | 90.5% | 386.6 | 2.2 |
| B16 4K bidi GQA64 | 0.0 | 10.6 | 91.6% | 194.2 | 110.5 |
| B16 4K causal MHA64 | 0.0 | 492.1 | 90.7% | 194.0 | 110.3 |
| B16 4K causal GQA128 | 257.6 | 52.0 | 91.9% | 483.1 | 262.8 |

Local MiB counts L1/TEX load and store sectors for thread-local memory at 32 bytes per sector. Caches can satisfy these operations. Compiler spills and explicit thread-local data can both contribute. Helper DRAM peak is weighted by Nsight Compute kernel duration.
