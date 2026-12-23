# Dense NVFP4 SiTU-GLU backward on RTX 5090

The [adjoint follow-up](dense_situ_adjoint.md) improves the smallest shape to 1.51× and measures all four shapes again.

Both 8,192-token shapes exceeded 1.5× backward speedup in each of four interleaved groups. The two smaller shapes reached 1.26× and 1.29×. The comparator is the existing dense NVFP4 regional 4/6 forward with BF16 hidden, recomputation and MXFP8 backward. These are complete layer times including operand preparation, RNG, scale processing and GEMMs. They exclude attention, norms and optimization.

## Paired results

Torch 2.15.0+cu132 and CuTe DSL 4.9 on HOME. Fullgraph Inductor with explicit forward and backward CUDA Graphs. Each backward consumes a fresh forward. Measurements use GPU 0, 16 samples per arm, ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps. F, B and F+B are independently timed medians. Times are in microseconds.

| Tokens × input × hidden | MXFP8 B | MS-EDEN F | MS-EDEN B | B speedup | Group range | F+B speedup | Time to remove for 1.5× B |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2,048 × 768 × 256 | 120.8 | 33.1 | 96.3 | 1.255× | 1.235–1.256× | 1.571× | 15.7 |
| 4,096 × 512 × 1,280 | 216.8 | 66.0 | 167.9 | 1.291× | 1.285–1.295× | 1.458× | 23.4 |
| 8,192 × 768 × 1,536 | 579.3 | 151.7 | 383.0 | 1.513× | 1.506–1.517× | 1.679× | Met |
| 8,192 × 1,024 × 2,560 | 1,004.4 | 277.2 | 628.7 | 1.597× | 1.595–1.600× | 1.567× | Met |

[First panel](dense_situ_backward_pairs.json) used eight columns for all transposes. Its long shapes reached 1.497× and 1.580×. The profile showed increased dY transpose traffic, so the [long follow-up](dense_situ_backward_long.json) changed only dY to 32 columns. The table reports that follow-up for the two long cases. These are explicit schedules. The [previous training report](dense_situ_training.md) applies to the earlier implementation.

## Where the time goes

[Nsight Systems and Compute before](dense_situ_backward_before.json) and [after](dense_situ_backward_after.json) contain per-node durations, traffic, occupancy, tensor activity, warp stalls, register counts and local-memory sectors. These profiles use the first panel's eight-column schedule after optimization. The table sums median kernel durations from 12 graph replays. Gaps, two RNG setup fills outside the graph and profiler overhead make these totals differ from CUDA events.

| Shape | Fused dHidden GEMM, derivative and two rotations | dY preparation | Four rotated partners and scale rounding | Three other GEMMs | RNG, maxima and factors |
|---|---:|---:|---:|---:|---:|
| 2048 × 768 × 256 | 29.8 | 8.2 | 15.6 | 23.7 | 8.4 |
| 4096 × 512 × 1280 | 57.0 | 9.8 | 35.1 | 43.3 | 10.7 |
| 8192 × 768 × 1536 | 166.2 | 31.2 | 72.1 | 93.8 | 16.2 |
| 8192 × 1024 × 2560 | 283.7 | 38.9 | 115.6 | 173.3 | 23.0 |

- **Fused derivative.** The middle 8,192-token case fell from 186.1 to 166.2 µs. Its L2 traffic fell from 289.5 to 177.2 MB and long scoreboard stalls from 25.0% to 10.4%. Shared store bank conflicts fell from 2.68 million to 0.34 million with XOR exchange. Registers increased from 87 to 93, occupancy held at 35.4% and local load/store counters were zero. Tensor activity was just 5.8% over the whole kernel. Most work in this kernel is outside the MMA loop. Its two 128-point transforms, FP32 derivatives, quantization and reductions still run serially with parts of the GEMM. The widest case used padded scratch and still recorded 4.64 million shared store conflicts.
- **Small grids.** The 2,048-token derivative launches just 32 CTAs for 170 SMs. The two weight products launch 12 and 24 CTAs with 4.0% and 7.7% tensor activity. On the training shape those counts rise to 40 and 80 with 16.1% and 31.8%. The 320-CTA derivative there takes 57 µs and has 4.0% tensor activity. Each of the small grids leaves many SMs idle even when individual active SMs are busy.
- **Memory and launches.** Backward has 21 graph nodes, down from 46. For the 4,096-token model, RNG, reductions and other small operations cost 10.7 µs. Even removing this entire category misses the required 23.4 µs saving. Total L2 traffic went from 330 to 319 MB. Global bandwidth saturation cannot explain the small-grid results. Hardware counters use kernel replay on GPU 1 without cache flushing or clock changes. Replayed DRAM bytes depend on cache residency and should not be interpreted as streaming training traffic. The allocator recorded zero live or peak growth over 50 warmed graph replays. This excludes storage allocated during capture.

## Changes and remaining work

The fused forward writes BF16 gate and up pairs in 8×8 blocks for vector loads in the backward epilogue. The 128-point Hadamard butterflies use exact ±1 multipliers. Gradient codes use 16-bit stores, and aligned loads have a scalar fallback for unaligned dY. FP32 accumulation, MS-EDEN correction, E4M3 stochastic rounding, paired signs and 1×16 4/6 selection are preserved.

Scale finalization and partner rotation occupy independent CTAs in one launch and return the paired factors. Batched random draws use separate slices of one Torch uniform tensor for signs and stochastic rounding. This changes the random sequence at a given seed and can extend the lifetime of the random buffer. It stays opt-in. Partial gradients retain separate draws. There is no new model-scale convergence claim for this RNG schedule.

The [36 tuning trials and split-K measurements](dense_situ_backward_trials.json) include nine trials per shape on GPU 1. The tuner tests eager training graphs with the chosen RNG policy and searches independent dY and partner widths, joint rounding, warp counts, derivative reuse, row restoration and scratch layout. All candidate checks passed with worst matched-draw relative L2 below 0.000018. The compiled panel uses measured schedules, so its results need independent verification on other hardware.

```python
from rtx.autotune.situ_eden import tune_situ_eden
from rtx.experimental_situ_eden import situ_eden

result = tune_situ_eden(x, gate_up, down, batch_draws=True, max_trials=9)
y = situ_eden(x, gate_up, down, schedule=result.config)
```

Next experiments in order of expected impact on the two misses:

1. Split the work inside the derivative tile. Test a second pass reading FP32 dHidden against the fused kernel, so the rotations can run with more CTAs and fewer live registers. Preserve the two orthogonal 128-point reductions and count the extra full-matrix traffic. A 128-wide rotation prevents arbitrary subdivision without communication.
2. Improve weight-gradient parallelism. An isolated four-way FP32 workspace split took the smallest down dW from 9.34 to 7.42 µs. On the training shape the best down dW saving was 0.64 µs and gate/up dW regressed from 15.68 to 20.86 µs even with a two-way split. Keep the current GEMMs until a broader solution beats those costs.
3. Test producing partial corrected maxima inside the quantizers and finishing them in the joint grids. There are eight reduction nodes. Count any required initialization or extra reads and keep current scaling.

## Reproduction

```sh
python -m pytest -q tests/test_situ_eden.py tests/test_situ_square.py tests/test_situ_ms_eden.py
python -m benchmarks.compare_fused_situ_eden pairs.json --backward
python -m benchmarks.compare_fused_situ_eden long.json --backward --long-dy
schedule='{"joint_round":true,"batch_draws":true}'
nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -t cuda --sample=none --cpuctxsw=none --export=sqlite -o timeline python -m benchmarks.profile_situ_backward timeline.json --mode timeline --arms eden --schedule "$schedule"
metrics=$(python -c 'from benchmarks.report_situ_backward import METRICS, EXTRA; print(",".join((METRICS | EXTRA).values()))')
ncu --profile-from-start off --replay-mode kernel --cache-control none --clock-control none --graph-profiling node --metrics "$metrics" -o counters python -m benchmarks.profile_situ_backward counters.json --mode counters --arms eden --schedule "$schedule"
ncu -i counters.ncu-rep --csv --page raw --print-units base > counters.csv
python -m benchmarks.report_situ_backward timeline.sqlite counters.csv after.json
```
