# Native CUDA stochastic rounding in the D512 decoder

[Protocol and commands](protocol.md) · [Full updates](models.csv) · [Phase breakdown](phases.csv) · [All layer samples summarized](layers.csv)

The 16-block D512 decoder cleared the per-direction targets on all nine selected layer cases. **Complete Muon updates reached 1.221× MXFP8 at 8K, 1.313× at 16K and 1.347× at 32K.** The 8K model missed the 1.30× target. The changed kernels reproduced the original NVFP4 training trajectory through the archived step 53. The comparison with MXFP8 continued for 256 additional steps.

## Training updates

| Tokens | MXFP8 ms | NVFP4 ms | Speed | Worst group | NVFP4 targets/s | Gain over prior NVFP4 | Warm NVFP4 MiB before → after |
|---|---:|---:|---:|---:|---:|---:|---:|
| [8,192](model8.json) | 19.630 | 16.078 | 1.221× | 1.220× | 509,521 | 0.45% | 2,569 → 2,555 |
| [16,384](model16.json) | 32.793 | 24.962 | 1.313× | 1.312× | 656,363 | 1.04% | 4,425 → 4,392 |
| [32,768](model32.json) | 63.948 | 47.513 | 1.347× | 1.347× | 689,669 | 1.66% | 8,125 → 8,076 |

The prior comparison and MXFP8 comparison cover different windows. Each row uses the same schedules for both NVFP4 arms. All four paired groups improved in each same-precision run. At 8K the improvement is small enough to warrant another check before changing a default. Warm allocation depends on graph capture order. Setup costs and p95 and p99 interval latencies appear in [models.csv](models.csv).

The isolated speedups are larger than the full-update gains. The [8K](clock8.json) and [32K](clock32.json) timing audits reproduced all 309 losses, accuracies and gradient norms in each format and matched the corresponding final model, optimizer and RNG digests. Median phases in milliseconds follow.

| Tokens | Format | Forward | Backward | Cast | Clip | Optimizer | Refresh | F+B speed |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 8K | MXFP8 | 3.912 | 9.913 | 0.240 | 0.367 | 4.942 | 0.180 | 1.000× |
| 8K | NVFP4 | 2.640 | 7.614 | 0.238 | 0.368 | 5.018 | 0.176 | 1.348× |
| 32K | MXFP8 | 14.858 | 43.085 | 0.244 | 0.365 | 5.217 | 0.179 | 1.000× |
| 32K | NVFP4 | 10.069 | 31.428 | 0.244 | 0.367 | 5.212 | 0.178 | 1.396× |

At 8K the work after backward accounts for 36% of the NVFP4 update. At 32K it accounts for 13%. Holding MXFP8 fixed, 8K needs about 0.98 ms less NVFP4 work to reach 1.30×. Saving the same amount in both formats changes that calculation. A shared optimization would have to save about 4.2 ms in each arm to close the entire gap alone. Profile absolute time saved in both arms when considering optimizer changes.

## Layer measurements

The following ratios compare NVFP4 with genuine MXFP8. SiTU includes prenorm and both projections. QKV includes prenorm and ends before rotary and attention. O measures the output projection. Both precision arms compute input and weight gradients. The final column isolates the backward change against the original NVFP4 kernel.

| Operation | Tokens | Forward | Backward | F+B | Minimum F / B | Backward gain vs prior NVFP4 |
|---|---:|---:|---:|---:|---:|---:|
| [SiTU](situ8.json) | 8K | 1.864× | 1.408× | 1.537× | 1.848 / 1.401 | 3.95% |
| [SiTU](situ16.json) | 16K | 1.989× | 1.400× | 1.565× | 1.972 / 1.385 | 1.81% |
| [SiTU](situ32.json) | 32K | 1.898× | 1.415× | 1.545× | 1.882 / 1.406 | 1.98% |
| [QKV](qkv8.json) | 8K | 1.604× | 1.356× | 1.413× | 1.601 / 1.354 | 7.81% |
| [QKV](qkv16.json) | 16K | 1.527× | 1.665× | 1.635× | 1.524 / 1.660 | 5.89% |
| [QKV](qkv32stripe.json) | 32K | 1.389× | 1.570× | 1.529× | 1.372 / 1.564 | 6.21% |
| [O](out8.json) | 8K | 1.457× | 2.180× | 1.976× | 1.447 / 2.174 | 6.60% |
| [O](out16.json) | 16K | 1.564× | 2.531× | 2.286× | 1.560 / 2.525 | 4.11% |
| [O](out32.json) | 32K | 1.733× | 2.429× | 2.283× | 1.717 / 2.427 | 4.00% |

The [older 32K QKV raster](qkv32.json) reached only 1.310× forward, despite a 1.562× backward result. The full 32K run uses the previously selected [12-tile raster](../stripes/README.md). The RNG change affects backward only. Forward differences between like-precision runs are timing and execution-order effects.

## What changed

The full decoder makes 48 FP32 random draws per update. Each draw originally allocated a long vector for stochastic rounding. The experimental implementation reserves the original CUDA generator range, writes a four-word descriptor and retains the required signs. Each CuTe scale packer reconstructs its uniform from the seed, packet offset, ATen grid and logical scale index. This removes about 320, 640 or 1,280 MiB of logical writes per update, plus their reads. Actual GPU traffic depends on cache and scheduling.

The pass is scoped to the benchmark. The implementation depends on the Torch 2.15 CUDA 13.2 random lowering. It leaves public dispatch and numerical defaults unchanged. The new study checks training replay and speed. It supplies no new multi-seed convergence evidence. See the [longer validation study](../learning/README.md) for learning outcomes with the preceding implementation.

## Smaller routed experts

The two E32 top-four H128 cases use the Inductor seed pass on the original dynamic, square-weight SiTU recipe with the matched saved MXFP8 expert path. The NVFP4 control materializes the original draws. The rewrite and control agree byte for byte on outputs, route gradients, input and weight gradients and the post-replay CUDA RNG state across changed values, zeros and a second balanced permutation.

| Tokens | GPU | Forward vs MX | Backward vs MX | F+B vs MX | Backward gain vs prior NV |
|---:|---:|---:|---:|---:|---:|
| [4,096](bank5-0.json) | 0 | 1.144× | 1.028× | 1.069× | 2.04% |
| [4,096](bank5-1.json) | 1 | 1.169× | 1.040× | 1.088× | 2.70% |
| [8,192](bank0-0.json) | 0 | 1.241× | 1.241× | 1.239× | 2.66% |
| [8,192](bank0-1.json) | 1 | 1.229× | 1.263× | 1.251× | 3.51% |

Both shapes still miss both original phase targets on both boards. These are expert-only times with rescans and dynamic scales. Keep them separate from full-model timings and from the earlier normalized-input, nearest-rounding experiment.
