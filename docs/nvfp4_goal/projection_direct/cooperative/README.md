# Cooperative 4K D512 output projection

**Keep this schedule experimental.** The compiled result still misses 1.35× forward. All eight backward groups passed 1.20×. No training arithmetic or optimizer change was needed.

| HOME 5090 | MXFP8 F / B µs | NVFP4 F / B µs | F / B / joint vs MXFP8 | Lowest F / B group | Joint vs prior Direct |
|---|---:|---:|---:|---:|---:|
| [0](heldcoop0.json) | 9.99 / 34.76 | 8.76 / 24.79 | 1.158 / 1.404 / 1.339 | 1.125 / 1.388 | 1.010 |
| [1](heldcoop1.json) | 9.96 / 33.38 | 8.40 / 22.47 | 1.193 / 1.484 / 1.413 | 1.174 / 1.476 | 1.032 |

All operands enter in BF16. The [compiled comparison](../../../../benchmarks/compare_projection_cooperative.py) uses the [one-wave protocol](../wave.md). Four plans per arm compete on joint time before the paired tests. Both cards selected four input stages and 64×64 dW for the cooperative schedule. The Direct control uses the original pack. The experimental path uses the corrected reciprocal pack and eight concurrent MMA warps, so the joint gains include both changes. Three fresh draws per plan matched forward, dX, dW and RNG state exactly against Direct. Times are pooled medians. Ratios use within-group timing, with 12 fullgraph CUDA Graph replays per observation, 16 observations per arm, ABBABAAB / BAABABBA / BAABABBA / ABBABAAB and four-second gaps. GPU 1 reversed graph construction and pair order.

## Which part helped

The [GEMM screen](../../../../benchmarks/probe_projection_cooperative.py) covers 128 independent 128×128 CTAs. Each CTA divides its tile between eight warps arranged 4×2, leaving 64 FP32 accumulators per lane. The CuTe DSL 4.9 compiler aborted on the attempted 2×4 permutation, so the reproducer only includes 4×2.

- The [12 TMA schedules](ocoop0.json) reached 4.352 µs versus 4.384 µs with four math warps. The selected K128 configuration uses 384 threads, including a producer warp, four input slots and two 64×64 output slots.
- With [four separate K128 slots](async0.json) and 256 threads, having the math warps issue their own asynchronous copies took at least 4.604 µs. Having four warps issue TMA concurrently with one completion barrier each took at least 5.024 µs. Neither justified a full training comparison.

Each prepacked median uses 12 observations of 64 launches on GPU 0 after exact BF16 comparisons on four input draws. These data do not support spending more time changing just the math warp count. At the observed MXFP8 medians, the complete NVFP4 forward still needs to save about 1.0–1.4 µs. A future change should address the packing and launch costs shared across projections.

## Reproduce

Use the HOME Torch 2.15.0+cu132, CuTe DSL 4.9 environment with the repository on PYTHONPATH.

```bash
out=$(mktemp -d)
export CUBLAS_WORKSPACE_CONFIG=:4096:8
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.probe_projection_cooperative "$out/ocoop0.json" --tma-sweep
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.probe_projection_cooperative "$out/async0.json"
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_projection_cooperative "$out/heldcoop0.json"
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_projection_cooperative "$out/heldcoop1.json" --reverse
```
