# Initial routed SiTU backward profile on RTX 5090

This is the pre-integration study. The [integrated follow-up](optimized/README.md)
reaches **1.520×** on 30,720 tokens. The terms “current” and “probe” below
refer to the original 1.272× implementation and the 1.330× cast experiment.

## Paired timings

These are routed experts with fixed shuffled balanced assignments, including
gather, combine and route-weight gradients. Both sides use SiTU and NVFP4
forward. MX uses MXFP8 backward, EDEN uses NVFP4 MS-EDEN with hidden-width
route gradients. This excludes routing decisions, shared experts, optimizer,
compilation and graph capture. The [earlier study](../../situ_experts.md)
describes scaling differences, training checks and memory.

The [current pairs](pairs.json) tested both MX controls. The faster backward
control was AMAX for 15,360 and fused MX everywhere else. The difference
between MX controls was small at 30,720. The [cast experiment](row_cast_pairs.json)
reran that selected control per shape. Latencies below are pooled medians
in µs. The remaining time is probe latency minus MX latency divided by 1.35,
using the same pair. Ratios use the reciprocal median of the four within-group
EDEN/MX time ratios. Rounding and the two estimators can produce small
differences.

| Tokens | D | Experts × H | k | Current B vs MX | Probe pair MX B | Probe B | Probe B vs MX | Range | Probe F+B vs MX | Still needed |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 512 | 32 × 128 | 4 | 0.637× | 87.6 | 135.2 | 0.648× | 0.646–0.649 | 0.805× | 70.3 |
| 7,680 | 768 | 36 × 128 | 6 | 1.088× | 425.5 | 387.9 | 1.097× | 1.096–1.098 | 1.080× | 72.7 |
| 15,360 | 768 | 60 × 256 | 4 | 1.135× | 884.4 | 750.8 | 1.179× | 1.167–1.181 | 1.118× | 95.7 |
| 30,720 | 768 | 60 × 256 | 4 | 1.272× | 1,904.5 | 1,432.3 | 1.330× | 1.327–1.332 | 1.243× | 21.5 |

HOME GPU 0, Torch 2.15.0+cu132, CuTe DSL 4.9, driver 595.112.07.
Static fullgraph Inductor and separate CUDA graphs. Each backward gets a fresh
forward. Each observation averages five pairs, four groups in ABBABAAB,
BAABABBA, BAABABBA, ABBABAAB order with four-second pauses. The groups
share conditions. Ranges describe repeatability within this session.

## Why the first change helped

Inductor emitted one load of FP32 G and two identical BF16 stores. One buffer
fed the row rotation for the hidden gradient, the other fed the gathered
transpose for down dW. At 30,720 × 768 that is 180 MiB of logical traffic for
the cast alone. The [probe patch](row_cast.patch) rounds once in the row
packer, uses the rounded values in registers, and writes one BF16 copy for
the transpose. This removes a 45 MiB store and a 45 MiB read. The original
operations took 121.6 + 36.8 µs on GPU 1. The combined operation took 104.8 µs.
It still has to read FP32 and issue the BF16 store.

[Direct comparisons on GPU 1](effects.json) against unmodified hidden EDEN
gave 1.021×, 1.010×, 1.032× and 1.041× backward in ascending token order.
All 16 group ratios favored the probe. Forward, input, gate/up, down and route
gradients matched exactly at the same RNG state in eager and compiled graph
checks for each of these shapes. The row pack also matched with misaligned
FP32 input, zeros and an outlier. These checks cover the measured full-gradient
paths. Broader packed, partial-gradient and module qualification remains before
integration. The earlier training results apply to the original implementation.

## Where the current backward spends time

[Nsight Systems nodes and Nsight Compute counters](nodes.json) on GPU 1.
Each column sums per-node median µs over 12 unrolled graph pairs. The gaps
are median idle time inside the graph. They exclude external graph RNG setup.
Use the CUDA event pairs above for speed claims. [Probe timeline](row_cast_nodes.json)
was collected separately. Nsight Compute replay covered EDEN and fused MX,
with AMAX timed by events and Systems only. The report checks kernel identity,
grid, block and register counts before joining measurements. Traffic and stalls
from replay are diagnostic and can differ with cache residency.

| Work | 4,096 | 7,680 | 15,360 | 30,720 |
|---|---:|---:|---:|---:|
| G cast | 6.5 | 28.9 | 63.7 | 121.6 |
| G gather, transpose and rotation for down dW | 13.2 | 58.0 | 75.3 | 157.0 |
| G row rotation and packed gather | 5.6 | 25.5 | 30.2 | 59.6 |
| X transpose, rotation, 4/6 and gradient scale rounding | 12.4 | 50.3 | 75.6 | 150.1 |
| Other three matching operands and scales | 16.9 | 31.8 | 85.2 | 126.7 |
| Hidden GEMM, route dot, SiTU derivative and both rotations | 32.3 | 74.2 | 202.4 | 384.4 |
| dX and both dW GEMMs | 18.6 | 66.6 | 121.4 | 278.8 |
| dX combine | 4.1 | 12.5 | 71.2 | 133.1 |
| Random draws, peaks and other reductions | 14.8 | 22.6 | 32.0 | 60.1 |
| Kernel sum | 124.5 | 370.4 | 757.0 | 1,471.5 |
| Gaps | 4.3 | 4.9 | 4.8 | 4.8 |

The [schedule screen](screen.json) used eager CUDA graphs with 16 plans per
shape, alternating short batches against the installed plan. It varied fused
versus split adjoints, K depth for dX and dW, scale packing and transpose tiles.
All 64 trials matched the fixed-draw reference. Best observed improvements
were 2.6%, 1.1%, 0.7% and 0.4%. This was an exploratory screen with a
different compiler boundary. No plan was promoted.

## Experiments in order

1. **Qualify the row cast.** It preserves the current rounding point. Check
   packed tails and the module API, then test at the model boundary. Confirm
   behavior if a future Inductor version already deduplicates the cast.
2. **H256 fused derivative.** After the probe this takes 374 µs at 30,720.
   Reducing it by 6% alone would cover the remaining gap if other times hold.
   The current kernel has 35% occupancy, 6.5% tensor activity, 44% DRAM
   throughput, about 4.16M shared bank conflicts and 492k local sectors.
   Inspect the generated local loads and stores and the shared exchange.
   Try narrower live derivative panels and a different lane-to-bank mapping
   while retaining both rotations and the reduction order. Compare against
   the fused path. Simply splitting it already lost in the screen.
3. **G and X preparation.** The two token-axis transforms still do work
   per assignment, even for narrow experts. At 7,680 the transpose of G
   sees 122 MB L2 traffic and only 12 MB DRAM traffic. Try contiguous
   16-byte loads per lane, staging the next indexed rows ahead of the
   butterfly. For X, test sharing the 4/6 candidate decode and reducing
   instruction count. X reaches about 72% SM throughput and 21% DRAM here.
   Preserve the expert-local transform and the independent sign draws.
4. **dX materialization.** At H256 the combine reaches 93% DRAM throughput.
   Test scheduling dX immediately before combine to recover cache locality,
   then a tiled producer and reducer if needed. At 15,360 the probe needs
   96 µs. A 20% cut to the 199 µs adjoint and 25% cuts to both 74–76 µs
   preparations still leave about 19 µs. This is a budget, not a forecast.
5. **Give small H128 its own path.** At 4,096 the entire target is 65 µs.
   The probe would need a 52% cut. At 7,680 it needs 19%. Prefer MXFP8
   backward at 4,096 when throughput dominates. For 7,680 try a dedicated
   H128 epilogue that consumes each derivative once and emits both layouts.
   The current split path writes FP32 dHidden and reads it twice. The
   generic fused schedule alone did not improve the measured result.

## Reproduce

These commands describe the historical checkout. The row-cast patch is
already integrated. Use the [follow-up commands](optimized/README.md#reproduce)
for the current checkout. The report uses
the fixed 16/32-column schedules and the register signatures of this build
to distinguish two equal grids. Recheck the generated kernels when changing
the compiler or plans.

```bash
out=$(mktemp -d)
plans=docs/situ_experts/hidden_pairs.json
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_situ_experts "$out/pairs.json" --plans "$plans" --route-gradient hidden --control fused_mx amax
CUDA_VISIBLE_DEVICES=1 nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$out/timeline" python -m benchmarks.profile_situ_experts "$out/timeline.json" --mode timeline
metrics=$(python -c 'from benchmarks.report_situ_backward import METRICS, EXTRA; print(",".join((METRICS | EXTRA).values()))')
CUDA_VISIBLE_DEVICES=1 ncu --profile-from-start off --replay-mode kernel --cache-control none --clock-control none --graph-profiling node --metrics "$metrics" -o "$out/counters" python -m benchmarks.profile_situ_experts "$out/counters.json" --mode counters --arms eden fused_mx
ncu -i "$out/counters.ncu-rep" --csv --page raw --print-units base > "$out/counters.csv"
python -m benchmarks.report_situ_experts "$out/timeline.sqlite" "$out/nodes.json" --counters "$out/counters.csv"
cp -r rtx "$out/rtx"
patch -d "$out" -p1 < docs/situ_experts/backward/row_cast.patch
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$out:$PWD" python -P -m benchmarks.compare_situ_experts "$out/probe.json" --plans "$plans" --route-gradient hidden --control previous_best --memory
```
