# Can a square scale eliminate a second NVFP4 quantization?

Yes for a pure transpose. Reusing the same 16×16 maximum gives the same rounded scale and E2M1 codes in either orientation. This property does not extend to a new Hadamard rotation. In [MS-EDEN training](situ_nvfp4_backward.md), the two operands of dX rotate together over output channels and those of dW rotate together over tokens. Reusing plain transposed codes there would change the estimator.

The [CuTe experiment](../benchmarks/situ_square_kernel.py) reads each BF16 tile once during packing. One warp owns a 16×16 block. Square mode computes a warp maximum, encodes eight FP4 values per lane and transposes the packed nibbles with three warp shuffle stages. The independent control computes a separate 1×16 maximum along each axis and uses shared memory to exchange unquantized values. Both write both packed orientations, including replicated scales in the native MMA128 layout. Square mode saves conversion work, with identical output traffic. A single stored layout consumed in either orientation would require a different GEMM loader.

## Matched timings

Single RTX 5090, Torch 2.15.0+cu132, CuTe DSL 4.9. CUDA graphs include tensor-wide power-of-two outer scale reductions, packing, two forward GEMMs, SiTU and its derivative, and four backward GEMMs. All direct variants use round-to-nearest with no RHT or stochastic correction. All retain BF16 gate/up preactivations and packed transpose operands for backward. No norms or optimizer. W covers both weights, X includes input and gated product, and G includes upstream and gate/up gradients.

Ratios compare the specified square tiles with the one-read independent control, using the median of the four group speedups. Each group compares each variant to that control, rotating the pair order. Groups use ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps. The range is for the joint measurement.

| Tokens × width × hidden | Square operands | Forward | Backward | Combined | Combined range |
|---|---|---:|---:|---:|---:|
| 2048 × 768 × 256 | W | 1.002× | 0.999× | 1.000× | 0.998–1.051× |
| 2048 × 768 × 256 | WX | 0.997× | 1.000× | 1.000× | 0.991–1.006× |
| 2048 × 768 × 256 | WXG | 1.000× | 1.000× | 1.000× | 0.992–1.021× |
| 8192 × 768 × 1536 | W | 1.006× | 1.000× | 0.998× | 0.994–1.000× |
| 8192 × 768 × 1536 | WX | 0.985× | 1.002× | 0.995× | 0.990–0.996× |
| 8192 × 768 × 1536 | WXG | 0.985× | 0.987× | 0.986× | 0.984–0.989× |
| 8192 × 1024 × 2560 | W | 0.998× | 1.010× | 1.002× | 1.001–1.005× |
| 8192 × 1024 × 2560 | WX | 0.989× | 1.001× | 0.995× | 0.993–0.998× |
| 8192 × 1024 × 2560 | WXG | 0.989× | 1.000× | 0.996× | 0.994–0.997× |

## Numerical trade-off

Relative L2 against an unquantized FP32 SiTU MLP with identical BF16 inputs, parameters and upstream gradient. The first four columns use Gaussian inputs. The last column multiplies every 32nd input row by 12 and uses fresh upstream gradients. These are single synthetic draws per condition. They include forward representation differences, unlike the earlier fixed-forward gradient experiment.

| Tokens × width × hidden | Square operands | Output | dX | Gate/up dW | Down dW | Stress dX |
|---|---|---:|---:|---:|---:|---:|
| 2048 × 768 × 256 | independent | 23.23% | 23.46% | 23.47% | 23.20% | 31.67% |
| 2048 × 768 × 256 | W | 25.14% | 25.44% | 24.82% | 24.50% | 35.59% |
| 2048 × 768 × 256 | WX | 29.30% | 26.13% | 26.12% | 28.77% | 44.41% |
| 2048 × 768 × 256 | WXG | 29.30% | 29.42% | 29.39% | 29.27% | 47.45% |
| 2048 × 768 × 256 | mx | 23.22% | 15.19% | 15.16% | 19.56% | 26.25% |
| 8192 × 768 × 1536 | independent | 23.15% | 23.44% | 23.44% | 23.18% | 32.73% |
| 8192 × 768 × 1536 | W | 25.13% | 25.47% | 24.85% | 24.48% | 35.33% |
| 8192 × 768 × 1536 | WX | 29.34% | 26.13% | 26.16% | 28.79% | 43.83% |
| 8192 × 768 × 1536 | WXG | 29.34% | 29.42% | 29.45% | 29.33% | 46.97% |
| 8192 × 768 × 1536 | mx | 23.14% | 15.15% | 15.17% | 19.51% | 27.73% |
| 8192 × 1024 × 2560 | independent | 23.19% | 23.52% | 23.51% | 23.18% | 34.57% |
| 8192 × 1024 × 2560 | W | 25.16% | 25.54% | 24.90% | 24.54% | 36.97% |
| 8192 × 1024 × 2560 | WX | 29.48% | 26.24% | 26.23% | 28.96% | 46.39% |
| 8192 × 1024 × 2560 | WXG | 29.48% | 29.57% | 29.55% | 29.49% | 49.29% |
| 8192 × 1024 × 2560 | mx | 23.19% | 15.30% | 15.30% | 19.54% | 29.92% |

The mx row uses the existing fused SiTU implementation with NVFP4 forward and MXFP8 backward, a BF16 hidden product, regional outer scales and recomputation. Its runtime is contextual because the activation boundary, scaling, saved state and backward arithmetic all differ.

| Tokens × width × hidden | Independent joint ms | MXFP8-backward stack joint ms | Independent relative to MX stack |
|---|---:|---:|---:|
| 2048 × 768 × 256 | 0.0806 | 0.1534 | 1.903× |
| 8192 × 768 × 1536 | 0.4123 | 0.7844 | 1.901× |
| 8192 × 1024 × 2560 | 0.7298 | 1.2915 | 1.769× |

[Raw events and errors](situ_square.json) · [Benchmark](../benchmarks/situ_square.py) · [Independent layout and gradient tests](../tests/test_situ_square.py)

Run `python -m benchmarks.situ_square results.json` and `python -m pytest -q tests/test_situ_square.py` on a free SM120 device. The checked-in runner is a benchmark with explicit CUDA graphs. The experiment changes no dispatch defaults and does not assess convergence.
