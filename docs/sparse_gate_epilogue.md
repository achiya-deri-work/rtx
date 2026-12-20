# Grouped NVFP4 gate/up epilogue

20 December 2026 · [Raw paired timings](sparse_gate_epilogue.json.gz) · [Sparse encoder profile](sparse_moe_profile.md) · [Row-scaled SwiGLU](sparse_swiglu.md)

**Keep the compiled activation as the default.** Both on-chip activations
preserved the measured training outputs and gradients. Neither improved
expert forward on this workload. The same holds when the kernel is given
the exact product scale in advance and writes NVFP4 directly.

## Frozen block 4

Each row is a separate paired comparison. Times are CUDA event medians
in microseconds. Speedup is the reciprocal of the median of the four
within-group candidate/baseline latency ratios. A value above 1 favors
the epilogue. The gate measurement includes token packing, gather, fresh
weight packing, FC1, activation and product maximum. Expert forward adds
FC2 preparation, FC2 and the routed combine. The training measurement
adds the MXFP8 vector-Jacobian product for input, both weights and routing
weights. Routing decisions, attention and optimizer work are outside the
timed region.

| Activation | Scope | Baseline µs | Epilogue µs | Speedup |
|---|---|---:|---:|---:|
| SwiGLU | Gate through maximum | 83.31 | 90.96 | 0.917× |
| SwiGLU | Expert forward | 153.25 | 156.18 | 0.983× |
| SwiGLU | Expert forward + backward | 616.57 | 619.84 | 0.995× |
| SwiGLU | Expert forward, direct NVFP4 with supplied scale | 150.88 | 157.57 | 0.956× |
| SiTU | Gate through maximum | 84.70 | 91.58 | 0.926× |
| SiTU | Expert forward | 152.08 | 157.98 | 0.965× |
| SiTU | Expert forward + backward | 619.71 | 621.47 | 0.997× |
| SiTU | Expert forward, direct NVFP4 with supplied scale | 155.18 | 155.70 | 0.999× |

The table uses `verified_silu` and `verified_situ` from the archive. Each
arm has 16 interleaved samples in four groups, with four seconds between
groups. Each sample averages 128 graph replays for gate, 96 for forward
or 32 for forward plus backward. The first paired measurements of the
same dynamic maximum approach (`peakf`, `peakfsitu`) gave 0.968× and
0.982× forward, 1.001× and 1.004× with backward. The small differences
with backward changed sign. An earlier direct SwiGLU pair gave 0.951×.

Both runs used RTX 5090 cards, Torch 2.15.0+cu132 and CuTe DSL 4.9.
SwiGLU ran on GPU 0 and SiTU on GPU 1. Compare within each pair.
Both used the same frozen inputs, weights, routes and upstream gradients
from the 303M **SwiGLU** encoder, with 7,680 tokens, D768, E60, top four,
512 slots and H256. SiTU is an activation substitution on those tensors.
This study measures one block and makes no convergence or full-step claim.

## Implementation and numerics

The private `prepared(..., swiglu_pack="epilogue", outer=...)` experiment
uses [hybrid scaling](sparse_outer_training.md) and AMAX. It keeps the
parameter and backward layouts unchanged. Weight packing maps 64 gate
rows and their 64 up partners into each 128-column GEMM tile, with a
permutation within each half so a lane can write eight consecutive BF16
values. The kernel checks register ownership from the MMA layout before
compilation. It applies the FP32 decode factor, rounds the gate and up
to BF16, evaluates the activation in FP32 and saves the rounded BF16
product. Each warp emits a partial FP32 maximum. The normal power-of-two
reduction across those partials still runs before FC2.

The baseline compiler already combines activation with the first maximum
reduction. The epilogue avoids reading back 30 MiB of gate/up values but
still writes those 30 MiB and the 15 MiB product for training. It adds
activation math, direct stores and a reduction to the GEMM. The original
two-element stores gave 0.879× SwiGLU expert forward (`first`). Vector
stores and revised activation math reached 0.952× (`vec`). Moving the
maximum into the GEMM and allowing independent store turns narrowed the
gap further. The original gate-only pairs did not include the maximum.

On the frozen block, the compiled baseline and the final epilogue matched
exactly for saved preactivations, saved product, output and all four
gradients. The FP32 maxima were 376.36615 and 82.31433. Reducing after
the BF16 store would give 376 and 82.5. The private path follows the
compiled FP32 reduction. Eager execution or another compiler can round
differently, which can matter at a power-of-two boundary. The SiTU
kernel uses an FP32 polynomial near zero and an exponential branch for
larger inputs. A single approximate tanh instruction changed 5,305 of
7,864,320 BF16 products against the compiled reference in the first trial.

Direct NVFP4 packing is a benchmark-only diagnostic. The global product
maximum depends on other CTAs. The benchmark supplies its scale from a
previous identical replay, 1/4 for SwiGLU and 1/32 for SiTU. The kernel
still saves both BF16 tensors. It also writes E2M1 codes and MMA-layout
E4M3 scales for FC2. Both match the standalone pack byte for byte, and
the combined output matched exactly. The supplied scale is valid only
for that frozen input. Live training would need a separate scaling policy.

## Reproduce

Use the frozen fixture generated by `benchmarks.profile_sparse_moe` in
expert mode. Run on an idle SM120 GPU with `CUDA_VISIBLE_DEVICES` set
to its index. The two ordinary arms use full-graph Inductor compilation.
The direct arm captures the CuTe launches in a CUDA graph with the scale
already available.

```bash
python -m benchmarks.sparse_gate_epilogue block4.pt silu.json --activation silu --scope gate forward train direct
python -m benchmarks.sparse_gate_epilogue block4.pt situ.json --activation situ --scope gate forward train direct
python -m pytest -q tests/test_nvfp4_gate_epilogue.py tests/test_nvfp4_swiglu.py tests/test_pingpong.py
```
