# Exact Muon scheduling on the 1B masked encoder

On HOME GPU 1, an RTX 5090, the integrated schedule reduced the training
step from **86.11 to 81.67 ms**. Both arms used the same prepacked NVFP4
weights, MXFP8 attention, fused RMSNorm producer, 12,800-token batch,
five Newton–Schulz iterations, FP32 masters and FP32 Nesterov state.
The serial control retained its tuned expert Gram kernels.
[Timing samples and probes](muon_schedule.json.gz) · [Pilot](muon_overlap.md)
· [Optimizer usage](../packed_training.md)

| NVFP4 scope | Serial median / p95 / p99 ms | Tuned median / p95 / p99 ms | Paired speedup |
|---|---:|---:|---:|
| Complete optimizer | 45.56 / 46.01 / 46.05 | 41.23 / 41.64 / 41.79 | 1.105× |
| Full step | 86.11 / 86.86 / 87.09 | 81.67 / 82.06 / 82.07 | 1.055× |

Mean wall time implies 148.5k → 156.6k tokens/s. A separate first pass
measured 1.108× and 1.055×. All four groups favored the new schedule in
each pass. The final run compared 792 buffers byte for byte after one
identical-gradient update. The tuned path then completed 128 consecutive
updates with fresh batches at 82.20 ms on average, with finite loss and
no scale repairs. This short continuation checks execution stability.
It does not establish long-run convergence.

## Decisions

- **P0.** Two matrices per momentum launch on a side stream, overlapping
  the current solve. Split the 200 gate/up matrices into groups of 100.
  Keep normalization and final publication at their original bank size.
  The captured bank update used 237.5 MiB of peak temporary allocations,
  compared with 250 MiB for serial in an isolated 12-layer replay. The
  timing harness itself needs additional space for the restore snapshot.
- **P1.** The fused norm partials matched Torch on 19,200 lookahead norms.
  For E100 H256 D1024 on Torch 2.15.0+cu132, the ATen grids use three
  partitions for gate/up and six for down. Only that measured geometry,
  SM count and toolchain admit the candidate. The best fused variant took
  5.97 ms in the two-layer search against 5.59 ms for the winner. The
  tuner kept separate normalization.
- **P2 and P5.** The winning four-stage wide application and three-stage
  polynomial used two 64-column panels and four polynomial warps. The
  final update kept the three-stage dual writer with fit unroll two.
  The two-layer screen measured 5.68 ms for the simple overlap schedule,
  5.66 ms with only the polynomial change, 5.67 ms with only the application
  change and 5.59 ms together. The individual differences are small.
  The joint schedule was confirmed against serial. A fixed overlap schedule
  remains a reasonable lower-cost choice for identical hardware and shapes.
- **P3.** For the 12 square 1024-wide output projections, computing the
  symmetric products with CuTe reduced the five-step solve from 1.934 to
  1.323 ms in confirmation. The rectangular apply still uses Torch.
  Whole-solve parity tests cover batches of two and twelve at widths
  512, 768 and 1024.
- **P4.** The experimental dW epilogue accumulated squares of the rounded
  BF16 gradient into FP32 warp partials. On synthetic E100 inputs, combining
  dW and norm took 109 versus 131 µs for gate/up and 32 versus 40 µs for
  down. The gradients matched, but 11 of 48 FP32 norms differed by up to
  1.14e-7 relative. That changes the clipping reduction tree and can affect
  FP32 state. The follow-up below measures the integrated version.
  The original measurements above used the Torch reduction.

The two new searches took 7.06 and 1.96 s in this environment. At the
observed step saving, about 2,030 updates repay those searches. The
measurement excludes existing layer tuning and compilation. A separate
process retrieved both schedule records in 14.5 ms before compiling the
selected kernels. Fresh replay matched all 98 compared expert buffers.

## Integrated clipping replay

The optimizer now searches both routed dW products together with their
FP32 norm. The CuTe epilogue reduces the same rounded BF16 gradients that
it writes. Automatic selection requires identical dW on matched operands,
a relative norm difference at most 1e-6 and a confirmed time saving
above 1.5%. All twelve layers chose fusion for E100 H256 D1024 with
512 routed tokens per expert. [Raw timings and selection records](muon_clipping.json.gz)

| Matched comparison | Control median / p95 / p99 ms | Selected median / p95 / p99 ms | Paired speedup |
|---|---:|---:|---:|
| Forward, backward and global norm, Torch vs fused | 42.58 / 43.57 / 43.58 | 41.48 / 42.48 / 42.49 | 1.026× |
| Optimizer, serial vs tuned, both with fused norm | 44.40 / 44.88 / 45.17 | 40.07 / 40.40 / 40.48 | 1.109× |
| Full step, serial vs tuned, both with fused norm | 85.19 / 85.85 / 85.85 | 80.35 / 81.13 / 81.41 | 1.060× |

Each row compares one change on the same GPU. The last two rows include
the reduction in the optimizer timer and the partials in backward.
The ratios cannot be multiplied. The scheduled update matched 792 buffers
byte for byte on identical gradients. The ensuing 128 updates averaged
81.23 ms with finite metrics and zero scale repairs.

The first row compares two captured training graphs with fixed weights.
They returned the same loss and accuracy. Separate backward replays
differed in 164 of 194 gradient tensors. Repeated replays of the original
Torch-reduction graph also showed variation with the RNG restored.
To isolate reduction error we recomputed the Torch norm on the **same**
gradients as the fused graph. Both returned 5.495689392. Across the 24
routed banks, the maximum relative difference was 1.015e-7. Use
`grad_norm="torch"` when the original reduction order is required.

## Reproduction

Use the original [1B study](../packed_1b_overnight.md) work directory
containing the verified initialization, train and validation inputs, and
layer caches. Use a new output directory for each measurement.

```bash
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.benchmark_packed_muon "$WORK" "$OUT/nv" --compare-clipping
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.benchmark_packed_muon "$WORK" "$OUT/mx" --arm mx_norm --steps 32
```

The [driver](../../benchmarks/benchmark_packed_muon.py) restores optimizer
state, weights, published operands and CUDA RNG before each timed sample.
The two captured updates use the same model and training graph. Synchronized
wall time includes clipping, weight publication, fallback AdamW and the
host overflow check where applicable. Setup, state restore, validation
and saves are outside timing. The four groups follow ABBABAAB, BAABABBA,
BAABABBA and ABBABAAB with four-second gaps. Each scope has 16 samples
per arm. Speedups invert the median within-group latency ratio. Tail
percentiles are descriptive for this small sample.

## MXFP8 and other geometries

An MXFP8 arm with only the dense square change went from 97.51 to
96.91 ms per step. Extending the schedule across homogeneous MXFP8
expert pairs lets the regular MXFP8 publisher consume a reusable pair
of BF16 staging banks. It retains both orientations and does not use the
delayed NVFP4 scale policy.

| MXFP8 scope | Serial median / p95 / p99 ms | Tuned median / p95 / p99 ms | Paired speedup |
|---|---:|---:|---:|
| Complete optimizer | 47.84 / 48.19 / 48.24 | 43.44 / 43.71 / 43.83 | 1.101× |
| Full step | 97.63 / 98.26 / 98.26 | 93.08 / 93.63 / 93.81 | 1.048× |

All 897 compared buffers matched after the fixed-gradient update. The
64-step continuation was finite. The same GPU measured the two formats
in separate sessions. The ratio of the tuned medians is about 1.14×.
Only the schedule comparisons within each format were interleaved.

The following holdouts are six-layer synthetic NVFP4 expert updates on
HOME GPU 0. Each uses real CuTe kernels and synthetic gradients, with
matched restored state before each replay. These intervals exclude the
rest of the encoder, clipping, dense parameters and fallback AdamW.

| E × H × D | Serial ms | Selected ms | Paired speedup | Selected schedule |
|---|---:|---:|---:|---|
| 128 × 128 × 768 | 6.647 | 6.016 | 1.104× | Five matrices per momentum launch, unsplit solve |
| 60 × 256 × 768 | 8.301 | 7.628 | 1.086× | Two matrices per launch, unsplit solve |
| 32 × 128 × 512 | 1.438 | 1.437 | 1.000× | Serial |

The different choices support retaining a small schedule search and
serial fallback. The absolute speedups on these banks cannot be carried
over to whole models without measuring the remaining work.
