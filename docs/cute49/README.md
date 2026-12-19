# CuTe DSL 4.9 on RTX 5090

The [native RTX ping-pong follow-up](pingpong.md) measures full training
layers with the new schedule in the tuner. This page covers the initial
experiments. The compiler upgrade alone was [nearly neutral](../cute_dsl_49.md).

These trials cover the SM120 paths we can use from [CUTLASS 4.9](https://github.com/NVIDIA/cutlass/releases/tag/v4.9.0)
and the intervening [4.8 release](https://github.com/NVIDIA/cutlass/releases/tag/v4.8.0).
Some instructions already existed. The comparisons include new ways to
express and schedule them. All times below use 4.9 on both sides.

## Prequantized GEMM

I adapted NVIDIA's [SM120 persistent ping-pong kernel](https://github.com/NVIDIA/cutlass/blob/v4.9.0/examples/python/CuTeDSL/cute_ext/blackwell/dense_gemm/sm120_dense_block_scaled_gemm_persistent_pingpong.py).
Two math warp groups alternate tiles, overlapping one group's epilogue
with the other's main loop. It uses a TMA producer, `PipelineOrder`,
`dot_block_scaled` and TMA stores. The trial compares whole schedules.
It cannot attribute a speedup to an individual instruction.

| Format | M × N × K | Best RTX, µs | Best ping-pong, µs | Paired speedup |
|---|---|---:|---:|---:|
| NVFP4 | 2048 × 2048 × 768 | 9.984 | 8.448 | 1.182× |
| NVFP4 | 8192 × 4096 × 1536 | 107.213 | 92.646 | 1.179× |
| NVFP4 | 16384 × 768 × 2048 | 48.000 | 41.472 | 1.161× |
| MXFP8 | 2048 × 2048 × 768 | 15.616 | 13.670 | 1.145× |
| MXFP8 | 8192 × 4096 × 1536 | 193.113 | 169.318 | 1.128× |
| MXFP8 | 16384 × 768 × 2048 | 89.344 | 77.645 | 1.144× |

Inputs are prequantized once by RTX. Both arms read the same payloads and
MMA128 scales. The NVFP4 patch applies the product of the two outer scales
in FP32 before narrowing once to BF16. The MXFP8 patch switches the MMA
and permutation, with E8M0 scales per 32 values. A 64×16 epilogue failed
the exact check and was excluded. The retained schedules matched RTX's
BF16 outputs exactly, including a separate replay check with changed data
and scales.

NVFP4 compares six schedules per side and MXFP8 four per side. RTX varies
warp layout, persistence and the NVFP4 anchor. The challenger varies
epilogue size, raster order with swizzle, and NVFP4 K tile. The winner on
each side has the lowest median across the measured samples. Selection
and reporting use the same data. These are bounded comparisons on aligned
shapes. They exclude packing, graph construction, the optimizer and
backward. No external example is imported by the RTX runtime. The follow-up
restricts scheduling to full tiles and checks graph lifetimes. Comparing
independently tuned portfolios across GPUs remains open.

## Saved MXFP8 SwiGLU

The new [warp transpose](../../rtx/kernels/mxfp8_warp_reblock.py) uses
one warp per 32×32 block, packed E4M3 to BF16 conversion, BF16 pairs,
`movmatrix_trans` and FP32 requantization. It preserves the BF16 boundary
for the saved product. It prepares both down-weight gradient operands
without shared-memory exchange or a block barrier.

| Tokens × input × hidden | Prepare dW, 4 warps | Compiled forward + backward, 4 warps | Compiled forward + backward, 8 warps |
|---|---:|---:|---:|
| 2048 × 768 × 2048 | 1.089× | 0.996× | 0.999× |
| 8192 × 1536 × 4096 | 1.351× | 1.006× | 1.006× |
| 16384 × 768 × 2048 | 1.548× | 1.018× | 1.019× |

The table uses MMA128 for isolated preparation and the same compiled
training schedule with backward overlap for all three arms. The compiled
comparison includes the input and all parameter gradients, verified
exactly on fresh inputs and graph replay. Disabling overlap gave similar
results. The whole-layer changes are within 2%. At 160 tokens the warp
kernel ran at 0.50× and the two grouped expert cases reached only
0.75–0.91×. Fixed plans retain the original shared-memory kernel. The
[saved MLP tuner](../mxfp8_mlp.md) can try 4 or 8 warps, with a matched
4-warp seed starting at 2048 tokens. The trial budget stays fixed.

## Other SM120 trials

| Workload | Result and decision |
|---|---|
| BF16 transposed MXFP8 quantization | Repaired padded `cp.async` partitions. Warp transpose reached 1.33× and 1.51× against the basic MMA128 path, but only 1.22× and 1.03× against the best tested existing schedule. Large row-major fell to 0.95× against the fastest copy. Leave standalone selection unchanged. |
| Strided K pack, gain, optional RMSNorm and RoPE | Packed BF16 decode and native FP8 encode were byte-exact on D64 and D128, including empty sequences and tails. No consistent gain over inline PTX. |
| Saved gate/up unpack and SiLU backward | BF16 decode matched the original bytes and reached 0.96–1.00×. |
| NVFP4 4/6, MSE5, LSQ1 | Paired native decode and encode preserved bytes. At 16384 × 2048 they reached 0.95–0.98×. Corrected public quantizer allocation and layout metadata for MMA128. |
| Expert weight packing, two orientations | Automatic vector copies with predicated origins on aligned full tiles reached 1.00–1.004× asynchronously. Synchronous copies reached 0.94–1.00×. |
| Routed BF16 rows | TMA gather4 with direct or TMA stores reached 0.76–0.97× against vector loads even with a precomputed row map. |
| Packed Sinkhorn forward and backward | Extension warp reduction reached 0.96–0.97× with up to 2.39e-6 absolute difference. Preserve the existing reduction. |
| Compiler options | Per-call legacy compilation and Python division semantics were within about 1% on pack and saved activation probes. Keep the extension compiler and current division semantics. |

The [extension attention example](https://github.com/NVIDIA/cutlass/blob/v4.9.0/examples/python/CuTeDSL/cute_ext/blackwell/attention/prefill/fmha.py)
and [SM100 block-scaled fusion code](https://github.com/NVIDIA/cutlass/blob/v4.9.0/examples/python/CuTeDSL/helpers/efc/dense_gemm/sm100/_blockscaled.py)
depend on hardware paths absent on SM120. CUDA 13.2 ptxas for
`sm_120a` rejected the scatter4 and stochastic FP8x4 forms tried here.
No performance result is inferred for those paths.

## Protocol and reproduction

[Raw samples](samples.json.gz) include group order, CUDA event timings in
microseconds, clocks, power, memory and temperature snapshots. Python 3.13,
Torch 2.15.0+cu132, CuTe DSL 4.9.0, RTX 5090. Devices were checked for
existing compute processes before starting. Graphs capture eight calls.
Each sample warms up for four replays then averages the recorded replay
count. Full runs use ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four
seconds between groups. A runs the base and B runs every other variant,
reversing their order on alternate groups. That gives 16 samples per arm.
Tables use the reciprocal of the median within-group challenger/control
latency ratio. The raw harness also records median reciprocal ratios
against the base. Quick screens use the first group only. Interpret small
differences as inconclusive.

The archive preserves the original runs. The quick `quant` screen included
an extra 128-row tile. Use `transpose` for the expanded BF16 comparison.
The full `nvfp4` timings preceded the changed-input check, which ran in
`nvfp4_replay_check`. The MXFP8 run includes that check after timing.
The compiler comparisons inside `pack` and `saved` use the same installed
4.9 package. The numerical checks compare implementations at fixed precision
and do not measure training convergence.

The final targeted Torch 2.15 run passed 101 tests. Six cases skipped
because the adaptive decoder is inactive for amax. The extra offset-view
check passed on the same build. The focused Torch 2.14.1 quantization
and backward run passed 130 tests with six skips. These runs overlap in
coverage.

Run from the repository root in the pinned environment on an idle GPU.

```bash
export CUDA_VISIBLE_DEVICES=0 CUTE_DSL_USE_EXTENSION_COMPILER=1
WORK=$(mktemp -d)
python -m benchmarks.cute49_trials reblock "$WORK/reblock.json"
python -m benchmarks.cute49_mlp "$WORK/mlp.json"
python -m benchmarks.cute49_quant "$WORK/transpose.json" --bf16
for family in pack saved; do
    python -m benchmarks.cute49_trials "$family" "$WORK/$family.json" --quick
done
for family in quant moe gather reductions; do
    python -m "benchmarks.cute49_$family" "$WORK/$family.json" --quick
done
```

For the GEMM trials, set `CUTLASS` to a checkout of NVIDIA CUTLASS at
`v4.9.0`. Use the same shell and temporary directory.

```bash
EXAMPLES="$CUTLASS/examples/python/CuTeDSL"
SRC="$EXAMPLES/cute_ext/blackwell/dense_gemm/sm120_dense_block_scaled_gemm_persistent_pingpong.py"
echo "160ed8bd0381c6f5da1fa2b8c9f80468347e81967265f31f1efb336d6c0b4a50  $SRC" | sha256sum -c -
patch -F0 -o "$WORK/rtx_scaled_pingpong.py" "$SRC" <docs/cute49/outer_scale.patch
patch -F0 -o "$WORK/rtx_mx_pingpong.py" "$SRC" <docs/cute49/mxfp8.patch
export PYTHONPATH="$PWD:$WORK:$EXAMPLES"
python -m benchmarks.cute49_pingpong "$WORK/nvfp4.json"
python -m benchmarks.cute49_pingpong "$WORK/mxfp8.json" --mx
```
