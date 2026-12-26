# E32 SiTU backward with prepacked weights

[E32 gate scheduling and packing](gate/README.md) cleared 1.35× full MXFP8 separately for forward and backward in all 24 groups at 8K. At 4K backward reached 1.139–1.140×. With the same gate schedule and balanced graph construction order, each AdamW writer beat fresh NVFP4 in 44 of 48 complete update groups. These are isolated routed layers. The measurements below use the earlier schedule.

At 8,192 tokens, **NVFP4 backward gained 6.1–7.7% over the previous NVFP4 schedule**. Against full MXFP8, forward plus backward cleared 1.35× in all eight groups. Backward alone cleared it in four groups, all on GPU 1. At 4,096 tokens backward gained 9.5–10.8% over the old schedule and still missed 1.35× MXFP8 on both cards.

The [original slowdown on E128](../../../order/README.md) came from a change in launch order. E32 has a different problem. Both NVFP4 schedules already have their column-packed weights before backward. They still need the current gradients and saved activations for [four different products](../../../README.md). In particular, the two weight gradients use a matched randomized Hadamard transform across expert slots. The optimizer cannot supply either operand of those products.

## Isolated routed layer

Each row covers 32 experts, D512, H128, top four, one HOME RTX 5090. The two sizes give 512 and 1,024 slots per expert. Times are pooled medians in µs. Gains and speedups are medians of four group ratios. The previous NVFP4 implementation is the [compact AdamW writer](../README.md). The MXFP8 control uses MXFP8 for all six products. The update includes AdamW and its weight preparation. Routes are supplied, with no router, shared branch or per-step host check.

| Tokens | GPU | Backward µs, previous → new | Backward gain | Update gain | F / MX | B / MX | F+B / MX | Update / MX |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 0 | 85.58 → 77.36 | 10.80% | 3.37% | 1.457× | 1.125× | 1.240× | 1.101× |
| 4,096 | 1 | 82.91 → 75.64 | 9.52% | 3.00% | 1.442× | 1.109× | 1.226× | 1.094× |
| 8,192 | 0 | 143.25 → 135.04 | 6.08% | 3.77% | 1.434× | 1.317× | 1.356× | 1.204× |
| 8,192 | 1 | 141.04 → 130.94 | 7.72% | 1.89% | 1.452× | 1.370× | 1.397× | 1.232× |

All 16 groups improved backward and complete updates against previous NVFP4. All 16 passed the forward threshold against MXFP8. On GPU 0 at 8K, 177.80 µs / 1.35 gives a backward budget of 131.70 µs, about 3.34 µs below the new pooled median. At 4K the shortfall is 12.9–13.5 µs. These estimates use pooled timings. Qualification requires every group to pass. The unchanged AdamW stage itself varied from a 3.3% loss to a 3.6% gain at 8K. Graph-resident allocation deltas were identical between NVFP4 schedules at both sizes. These deltas exclude setup peaks.

[Paired groups, p50, p95 and p99](timing.csv) · [Frozen protocol](protocol.md) · [Original kernel profiles](kernels.csv) · [Overlapping kernel intervals](overlap.csv)

## What changed

1. The [two dY paths](../../../../../../../benchmarks/situ_slot_dy.py) independently read incoming FP32 gradients and round to BF16. The token-axis transpose uses 64 columns and 128 threads. Starting it first lets row scatter overlap and avoids handing a BF16 temporary from one kernel to the other.
2. [CuTe product schedules](../../../../../../../benchmarks/situ_e32_gemm.py) use a K128 hidden gradient and K256 input gradient. At 512 slots the latter uses one input stage and at 1,024 slots it uses two. Both defer output stores. The two weight gradients also use schedules selected per shape.
3. The [single-site RNG rewrite](../../../../../../../benchmarks/situ_e32_seed.py) uses a [CUDA extension](../../../../../../../benchmarks/situ_e32_seed.cu) to publish the key, 512 signs and scaled route weights together. It depends on the Torch 2.15.0+cu132 lowering for this graph. Its exact replay check covers this isolated RNG site. Applying it inside a multi-layer graph would require checking the generator offsets and ordering again.
4. The [stream schedule](../../../../../../../benchmarks/situ_e32_overlap.py) starts the hidden gradient on the caller stream and overlaps down dW with the hidden gradient and SiTU derivative. MS-EDEN correction, stochastic scale rounding, Hadamard pairing, weight fits and optimizer math stay in place.

At 8K, backward with the two-stream dY plan took 141.21 µs against 143.25–143.59 µs for the mixed grid in the compiled layer. At 4K all three were within 0.01 µs. [Kernel screens](screens.csv) cover 20 dY alternatives under both warm and cache-pressure conditions and 46 product choices per shape. [Layer screens](layers.csv) cover four rounds on one card per shape, including alternate stream joins, operand preparation and tile sizes. Those measurements selected the schedule. The [paired comparison](../../../../../../../benchmarks/compare_situ_e32.py) then measured the same frozen plan on both cards in fresh runs.

## Where the time went at 8K

Medians of 26 profiled replays per arm after four warm replays, in µs. Each span is measured from the start of the first contributing kernel to the end of the last. The dY span includes intervening RNG work in the old schedule. The adjoint span includes down dW, hidden gradient and derivative. Durations of concurrent kernels cannot be added to obtain wall time.

| GPU | Schedule | dY span | dY overlap | Down dW | Down dW overlap | Derivative | Adjoint span | All backward kernels |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | Previous | 36.11 | 0 | 6.14 | 0 | 19.57 | 35.92 | 144.98 |
| 0 | New | 27.30 | 6.24 | 11.57 | 11.49 | 22.26 | 32.67 | 133.76 |
| 1 | Previous | 35.78 | 0 | 5.95 | 0 | 18.78 | 34.42 | 141.70 |
| 1 | New | 26.78 | 6.32 | 11.41 | 11.36 | 22.16 | 32.16 | 130.22 |

Down dW takes longer alongside other kernels, yet its combined interval shrinks. The largest interval reduction comes from dY preparation. The next substantial serial cost is preparing the saved expert input for gate/up dW at 19.3–19.7 µs. The GPU 0 gap is spread across several kernels including dX, token reduction and gate/up dW. The traces alone cannot establish a hardware cause. Test the input preparation and derivative together on more shapes before adopting this schedule in a trainer.

## Checks and reproduction

The comparison checks the output and four gradients against FP32. Current and candidate NVFP4 matched exactly across changed inputs, routes and incoming gradients, including CUDA RNG progression. Optimizer state matched at group boundaries and range checks passed. This benchmark leaves library defaults unchanged and does not measure convergence or whole-model speed.

Use Torch 2.15.0+cu132, CUDA Toolkit 13.2 and CuTe DSL 4.9. The [tests](../../../../../../../tests/test_situ_e32.py) include changed seeds and generator offsets under graph replay. Rebuild the five reports from archived measurements with `CUDA_VISIBLE_DEVICES="" python -m benchmarks.report_situ_e32`. To repeat GPU collection from the repository root in Bash, use an empty output directory.

```bash
set -e
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
export CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PATH MAX_JOBS=2
out=$(mktemp -d)
export TORCH_EXTENSIONS_DIR="$out/extensions"
python -c 'from benchmarks.situ_e32_seed import prepare; prepare()'
for gpu in 0 1; do
  export CUDA_VISIBLE_DEVICES=$gpu
  rev=(); idx=0; slots=1024
  if ((gpu)); then rev=(--reverse); idx=5; slots=512; fi
  python -m benchmarks.profile_situ_e32 "$out" "${rev[@]}"
  python -m benchmarks.probe_situ_e32_dy "$out/mix$gpu.json" "$idx"
  python -m benchmarks.probe_situ_e32_gemm "$out" "$slots"
  python -m benchmarks.screen_situ_e32 "$out/screen$gpu.json" "$idx" "${rev[@]}"
  python -m benchmarks.screen_situ_e32 "$out/mtb$gpu.json" "$idx" "${rev[@]}" --keys current tile tile+all tile+all+hidden tile+all+hidden1 tile+all+peaks tile+all+peaks1 tile+all+dx_wide
  python -m benchmarks.screen_situ_e32 "$out/seed$gpu.json" "$idx" "${rev[@]}" --keys current tile+all+seed+hidden1 tile+all+seed+peaks tile+all+seed tile+seed
  python -m benchmarks.screen_situ_e32 "$out/ztiles$gpu.json" "$idx" "${rev[@]}" --keys current tile+all+seed+hidden1{,+x,+z64,+x+z64,+swap,+x+swap,+z64+swap,+dx_full256low,+dx_freefull256,+dx_s256}
  python -m benchmarks.compare_situ_e32 "$out" "${rev[@]}"
  python -m benchmarks.profile_situ_e32_overlap "$out/window$gpu.json" "${rev[@]}"
done
CUDA_VISIBLE_DEVICES="" python -m benchmarks.report_situ_e32 "$out"
```
