# Fused NVFP4 SiTU with MS-EDEN and 4/6

See the [optimized dense 1×16 path, scheduling and language model results](dense_situ_training.md) for current guidance. The measurements below use the original schedules.

This is an opt-in dense training experiment for SM120. The [existing layer](nvfp4_mlp.md) keeps its MXFP8 backward. The [earlier experiment and paper notes](situ_nvfp4_backward.md) explain the estimators and their limits.

```python
from rtx.experimental_situ_eden import situ_eden

# BF16 X [..., K], gate_up [2H, K], down [O, H] on the same GPU
y = situ_eden(x, gate_up, down, square=True, alpha=0.5)
```

Use contiguous tensors with positive flattened M, K, H and O divisible by 128. The implementation assumes 32-bit element indexing. There is no bias, norm, routing, residual addition, optimizer fusion or higher-order gradient. The 4, 8 and 16 MMA warp options are explicit experimental schedules. Timings below use 16 for the custom epilogues. No first-hit tuner runs here.

## Arithmetic and storage

1. Form a detached FP32 factor for each row of X with `r = clamp(amax(abs(x)), 2**-12, 2**12)**alpha`. Pack X/r and the two weights. For each block, compare reconstructed SSE using the actual rounded E4M3 scales for amax/6 and amax/4. Select amax/6 on ties. The FP32 outer factor is the maximum absolute equalized entry divided by 1536, with a numerical floor on the maximum. Weights have unit equalizers. These operands still use current maxima.
2. Run the gate/up GEMM on NVFP4 operands. Its FP32 epilogue restores r, saves BF16 gate and up, and evaluates SiTU from the FP32 projection. A warp encodes the product directly to E2M1 with a fixed outer factor of 1/16. The caps 4 and 25 bound its magnitude by 100. Even the amax/4 grid fits since 4 × 448 / 16 = 112. Local E4M3 scales still use the actual maximum. The down projection consumes that product and returns BF16.
3. Reuse the packed forward operands as sources for backward. Each gradient product gets fresh paired randomized Hadamard transforms of width 128 on its own contraction axis. The non-gradient partner is decoded on-chip, transposed, rotated and quantized with 1×16 4/6. Its outer factor is 32 times the saved factor to cover the rotated range without an extra scan. This conservative choice can cost precision for very small blocks.
4. The down input-gradient GEMM epilogue reads saved BF16 gate and up, evaluates the analytic derivative in FP32 and multiplies by r. The same shared-memory tile feeds a channel rotation and a token rotation. Each produces its own packed gradient codes and corrected temporary scales. Neither the down input gradient nor the two gate/up gradients need a full BF16 matrix in global memory.
5. Each gradient uses MS-EDEN with E8M4 truncated provisional scales, FP32 projection correction, BF16 temporary scales and stochastic rounding to E4M3 after a maximum over the corrected scales. These scale-only passes remain. Signs and uniforms are drawn by Torch. Compensating the gradient by r cancels X/r in the gate/up weight product before quantization. The input-gradient epilogue divides by r. All returned gradients are BF16.

`square=True` shares a local scale across 16×16 entries for X, both weights and the product. `square=False` uses independent 1×16 groups. In both cases the scale bytes are expanded for native MMA loads. One saved forward payload per operand suffices, but a pure transpose cannot replace the two different backward rotations. Neither path achieves the hypothetical single compact scale byte per square throughout training.

## Correctness

The [tests](../tests/test_situ_eden.py) include a Torch oracle with matched signs and rounding draws, independent E2M1 grid selection and analytical gradients. A compiled graph initially moved one partner rotation into forward and regenerated the signs in backward. Gradient norms stayed plausible even when cosines dropped near zero. The rotated partner operator now takes and checks its paired gradient payload, keeping both rotations in backward. The replay test checks direction as well as changing RNG, and the benchmark rejects gross gradient misalignment before timing. Only corrected runs are retained.

## Measurements

One RTX 5090, Torch 2.15.0+cu132, CuTe DSL 4.9. The [harness](../benchmarks/compare_fused_situ_eden.py) compiles full graphs with Inductor and times explicit CUDA Graph replays. Pairwise orders are ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps. Each value is a median of 16 event samples per arm. Shapes are tokens × width × gated hidden width. Output width equals input width.

Both controls use regional 1×16 forward 4/6, BF16 hidden and recomputation. The older MS-EDEN control rotates original BF16 operands and corrects both sides. The MXFP8 control uses the same forward and MXFP8 backward. The new recipe changes quantization, operand sources, saved state and execution. This comparison measures the entire recipe. It does not isolate the benefit of NVFP4 versus MXFP8 arithmetic.

| Shape | Square forward µs | Square backward µs | Square total µs | MXFP8 control µs | Speedup | Earlier MS-EDEN µs | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2048 × 768 × 256 | 35.3 | 137.2 | 172.5 | 203.0 | 1.18× | 316.1 | 1.83× |
| 8192 × 768 × 1536 | 182.2 | 502.8 | 683.7 | 896.0 | 1.31× | 1723.0 | 2.52× |
| 8192 × 1024 × 2560 | 327.0 | 845.7 | 1172.8 | 1423.4 | 1.21× | 2776.0 | 2.38× |

The square times shown are from the MXFP8 pairs. Each speedup uses its own paired medians. For the small shape, square backward alone was slower than MXFP8 backward at 120.8 µs. The forward advantage paid for the difference. [Raw timings and gradient checks](situ_eden_fused.json)

## Should this use square scaling?

For MS-EDEN training, start with `situ_eden(x, gate_up, down, square=False)`. There was no repeatable performance advantage to sharing scales across tokens once the rotations required distinct backward operands. A [paired ablation](situ_eden_scales.json) changed only the forward scale grouping at alpha 0.5.

| Shape | 16×16 µs | 1×16 µs | 16×16 output error | 1×16 output error |
|---|---:|---:|---:|---:|
| 2048 × 768 × 256 | 172.7 | 171.1 | 29.40% | 21.36% |
| 8192 × 768 × 1536 | 685.1 | 683.8 | 29.34% | 21.39% |
| 8192 × 1024 × 2560 | 1162.6 | 1169.7 | 29.45% | 21.40% |

Errors are relative L2 on one Gaussian draw against the FP32 SiTU MLP from the same BF16 tensors. They include forward representation error. On the middle shape, the 1×16 single-draw dX, gate dW, up dW and down dW errors were 25.66%, 25.91%, 25.45% and 23.47%. With every 32nd input token amplified 12×, gate dW error reached 40.89% for 1×16 and 46.11% for square. These experiments do not measure long-term gradient bias or an optimizer's tolerance for that error.

## Learning check

The [paired regression probe](../benchmarks/situ_eden_learning.py) starts two 256-wide projections near a fixed FP32 teacher, feeds 512 new BF16 tokens per update, and trains only these projections for 100 AdamW updates with FP32 masters and BF16 visible parameters. Each arm gets the same initial weights, teacher, training inputs and 2048 held-out tokens for each of three seeds. The stress distribution amplifies every 32nd input by 6× during training and evaluation. The dense control uses FP32 arithmetic at BF16 boundaries.

The table shows mean held-out squared error divided by target energy, lower is better. Native uses the training forward. Common reevaluates learned BF16 weights with FP32 math for every arm. Initial common errors were 0.2041 and 0.2018 respectively.

| Arm | Ordinary native | Ordinary common | Stress native | Stress common |
|---|---:|---:|---:|---:|
| Dense control | 0.00012 | 0.00012 | 0.0947 | 0.0947 |
| Square, alpha 0 | 0.1134 | 0.0208 | 0.1951 | 0.1257 |
| Square, alpha 0.5 | 0.1130 | 0.0209 | 0.1943 | 0.1266 |
| Square, alpha 1 | 0.1136 | 0.0205 | 0.1985 | 0.1299 |
| Row, alpha 0.5 | 0.0646 | 0.0143 | 0.1573 | 0.1180 |

The row recipe improved both evaluations. Token equalization alone did little for the square recipe on this task. A substantial gap remains to dense regression, especially in native evaluation. The synthetic task measures recovery of a dense function and does not establish language-model convergence. [Per-seed results](situ_eden_learning.json)

## Reproduction

Run on a free SM120 GPU in the repository's Torch 2.15 and CuTe 4.9 environment.

```sh
python -m pytest -q tests/test_situ_eden.py tests/test_situ_square.py tests/test_situ_ms_eden.py
python -m benchmarks.compare_fused_situ_eden results.json
python -m benchmarks.compare_fused_situ_eden scales.json --ablate
python -m benchmarks.situ_eden_learning learning.json
```

The next performance experiments should isolate the cost of the double rotation in the down derivative epilogue, the scale-only finalizers and the original X and weight reductions. Delayed scaling, compressed preactivation saves, automatic schedule selection, grouped expert execution and matched model training remain open.
