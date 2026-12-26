# SiTU expert grouping and packing order

The existing ping-pong dW GEMMs schedule all experts on one grid. This
study changes when each expert's partner is prepared. The useful change
was to reverse the order of the X transpose tiles for gate/up dW, keeping
the all-expert GEMM. This adds no launch or workspace. The first experts
consumed by the GEMM are packed near the end of the producer grid.
CTA execution order is a scheduling tendency, never a correctness dependency.

## Full routed backward

[Native comparisons](native.json) use the [prior optimized plans](../optimized/paired.json)
on two HOME RTX 5090s with Torch 2.15.0+cu132 and CuTe DSL 4.9.
Both arms run NVFP4 SiTU forward, MS-EDEN backward, the hidden route gradient
and the same dX panels. All four rows use 60 experts, D768, H256 and top-4.
The 61,440-token stress case doubles the largest capacity to 4,096.

| GPU | Tokens | Original B µs | Reverse B µs | Paired B | Paired F+B |
|---:|---:|---:|---:|---:|---:|
| 0 | 15,360 | 661.3 | 664.8 | 0.9944× | 0.9946× |
| 0 | 30,720 | 1,241.4 | 1,236.1 | 1.0050× | 1.0021× |
| 1 | 30,720 | 1,211.1 | 1,206.6 | 1.0034× | 1.0033× |
| 1 | 61,440 | 2,738.6 | 2,726.7 | 1.0039× | 1.0028× |

The native 30K backward gain appeared in seven of eight groups. These
are small effects. Each group is a repeat in one session on its GPU.
A [separate 30K repeat on GPU 1](repeat.json) measured 1.0029× backward
and 1.0030× joint for native reversal, and 1.0042× and 1.0012× for 35+25.
The fixed, shuffled routing includes the expert gathers, combine and
route-weight gradients. Routing decisions, shared experts and optimizer
are outside the interval. All ratios here compare against the current
NVFP4 expert implementation. The earlier MXFP8 measurements stand separately.

Each compiled comparison used fullgraph Inductor, separate CUDA graphs,
five fresh forward/backward pairs per sample and four groups in ABBABAAB,
BAABABBA, BAABABBA, ABBABAAB order with four-second gaps. In the native
test GPU 0 used the original arm first and GPU 1 reversed the arm order.
Latencies are pooled medians. Speedup is the reciprocal median of the
four within-group candidate/original ratios using arm medians.
Forward and all four gradients matched exactly on two replays with
different inputs, upstream gradients and matched seeds.

## Why splitting was less useful

The [isolated screen](screen.json) measured 73 comparisons on captured dW
operands. It includes the joint partner pack, gradient scale rounding and
grouped GEMM. Each group receives a slice of the original uniform draws
and uses the global maxima. The token-gradient gather and transform must
finish before the global maximum and are outside this isolated interval.
The output is written directly into final gradient slices. Temporary packed
storage is reused between groups. All isolated dWs matched exactly.

GPU 0 tested equal divisors. GPU 1 tested uneven tails and reversed
producer order. Negative group sizes mean reverse packing, zero in the
full comparison leaves the original pair of operators untouched. The
screen averaged ten replays per observation without inter-group gaps.
The smallest two shapes have 32 or 36 H128 experts. Their best equal
splits lost on both dW paths. At 15K and 30K, 12 down dW tiles per expert
give 720 tiles for 60 experts, or five waves of up to 170 CTAs.
Two launches of 360 tiles each need six waves in total. The 35+25 split
for gate/up dW instead fits 840 and 600 tiles into nine waves, the same
count as one launch with 1,440 tiles. Each additional group still needs
another pair of kernel launches.

| Tokens | Gate/up dW schedule | DRAM read MB | L2 traffic MB |
|---:|---|---:|---:|
| 15,360 | All 60 | 54.2 | 376.9 |
| 15,360 | 35 + 25 | 54.2 | 378.3 |
| 15,360 | Reverse | 55.7 | 377.0 |
| 30,720 | All 60 | 148.2 | 720.1 |
| 30,720 | 35 + 25 | 108.5 | 721.5 |
| 30,720 | Reverse | 135.5 | 719.9 |

[Nsight Compute counters](traffic.json) cover each isolated pack/GEMM
graph in one profiling pass after writing a separate 256 MiB buffer.
This standardizes the starting cache pressure. Production cache contents
can differ. At 30K, down dW reads stayed near 101 MB for both 60 and 42+18.
The 35+25 gate/up split cut DRAM reads by 27% but improved [compiled
backward](grouped.json) by only 0.3% on either GPU. Its joint speedup
was 1.0012× and 0.9997×, with no peak allocation reduction. At 15K it
slowed backward by 1.7%. Splitting stays in the benchmark.

## Tuning

`SiTUExpertSchedule(reverse_x=True)` reverses the logical indices of the
X transpose CTAs only. The scale-rounding CTAs, random indexing, output
layout and GEMM are unchanged. Explicit schedules default to false.
The hidden-route tuner tries both orders starting at 48 MiB of packed X
including E4M3 scales, computed as padded expert rows × D × 9/16 bytes.
This threshold is a heuristic from the observed crossover. Search revision
5 keeps old winners separate. In [five trials each](tuning.json), the
30K shape selected reverse packing with dX width 128 and the 15K shape
kept regular packing with dX width 384. Both cache hits replayed their
choices with zero new trials.

## Reproduce

Run in the qualified GPU environment from the repo root. The screen
uses case indices 0–4 in ascending token order. Full comparisons use
`case,down,gate_up`. The benchmark-only Inductor pass replaces just the
targeted pack and GEMM. The native check uses the regular operator path.

```bash
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.bench_situ_dw_groups "$out/equal.json" 2 3 1 0
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.bench_situ_dw_groups "$out/wave.json" 3 2 1 0 4 --wave
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_situ_dw_groups "$out/groups.json" 3,0,35 3,0,-60 2,0,35
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_situ_dw_groups "$out/native0.json" 3,0,-60 2,0,-60 --native
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_situ_dw_groups "$out/native1.json" 3,0,-60 4,0,-60 --native --swap
CUDA_VISIBLE_DEVICES=0 ncu --profile-from-start off --replay-mode kernel --cache-control none --clock-control none --graph-profiling graph --metrics dram__bytes_op_read.sum,dram__bytes_op_write.sum,lts__t_bytes.sum -o "$out/traffic" python -m benchmarks.bench_situ_dw_groups "$out/order.json" 2 3 --counters
```
