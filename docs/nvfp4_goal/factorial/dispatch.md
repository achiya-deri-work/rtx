# Why projection-only slowed down in the dense AdamW study

**Launch gaps can reverse the whole-step ranking on this 32M model.** With ordinary compiled dispatch, the model with NVFP4 QKV and O and MXFP8 SiTU took 4–10% longer per step than all MXFP8. With both models using CUDA Graph replay, NVFP4 projections gained about 4% in throughput. Switching SiTU too brought that gain to 17.4–17.6%.

These are short deterministic performance checks. The [original 3,000-step runs](README.md) used ordinary training settings and remain the source for learning comparisons. Their 0.871× projection-only throughput was worse than in these interleaved tests. This experiment reproduces the direction and identifies one cause. It cannot attribute the full historical gap.

## Uninstrumented results

Times in ms per optimizer update for 8,192 targets. Each pair shows direct / replay medians. Throughput ratios compare the same dispatch mode against the corresponding MXFP8 control. The compact variant changes the O backward tile, joins the operands and fuses peaks. It keeps SiTU in MXFP8.

| Policy | GPU 0 ms | GPU 1 ms | Direct vs MX, 0 / 1 | Replay vs MX, 0 / 1 |
|---|---:|---:|---:|---:|
| MXFP8 | 11.879 / 11.634 | 11.567 / 11.272 | 1 / 1 | 1 / 1 |
| NV projections | 12.344 / 11.190 | 12.750 / 10.850 | 0.962 / 0.907 | 1.040 / 1.039 |
| NV projections, compact O | 12.356 / 11.122 | 12.503 / 10.776 | 0.961 / 0.925 | 1.046 / 1.046 |
| NV SiTU | 10.655 / 10.418 | 10.372 / 10.111 | 1.115 / 1.115 | 1.117 / 1.115 |
| Both NV | 10.448 / 9.893 | 10.497 / 9.603 | 1.137 / 1.102 | 1.176 / 1.174 |

Projection-only p95/p99 dropped from 13.006/13.851 to 11.204/11.204 ms on GPU 0 and from 13.381/13.431 to 10.889/10.898 ms on GPU 1. These are percentiles of 16 eight-step averages per mode, so the tail estimates are coarse. The [GPU 0](fbnofill0.json) and [GPU 1](fbnofill1.json) records include the raw sample order and all percentiles.

## Nsight Systems diagnosis

Five synchronized updates per cell on GPU 0 in a separate [trace](fbnftrace.json). A gap is any time between the first kernel start and final kernel end without a kernel executing on any recorded stream. This can include copy or synchronization work. Medians are computed per column. Instrumentation and synchronizing every step inflate gaps, especially for direct dispatch. Use the table above for throughput.

| Policy | Launches, direct / replay | Kernel union ms | Gap ms |
|---|---:|---:|---:|
| MXFP8 | 449 / 449 | 11.571 / 11.531 | 0.363 / 0.138 |
| NV projections | 516 / 518 | 11.243 / 11.087 | 2.654 / 0.183 |
| Compact O | 504 / 506 | 11.157 / 11.006 | 2.660 / 0.188 |
| NV SiTU | 510 / 512 | 10.343 / 10.328 | 0.705 / 0.189 |
| Both NV | 576 / 578 | 9.899 / 9.749 | 2.651 / 0.219 |

Projection-only cut 0.33 ms of kernel execution in the direct trace while adding 2.29 ms of gaps. Replay reduced its gap to 0.18 ms. Compact O removed 12 launches and saved about 0.07 ms on replay. SiTU alone has nearly the same number of kernels as projection-only and much smaller gaps. Launch count alone is a poor predictor.

## Controls and limitations

* The first attempt with ordinary nondeterministic training failed exact weight comparison after eight direct warmups, before replaying a graph. The maximum difference on the first tensor was 0.0009765625. That attempt supplied no timing.
* Both arms then used deterministic algorithms. PyTorch's deterministic initialization added 215 fills for MXFP8 and 479 for NV projections per direct step. With these fills enabled, replayed NV projections gained only 0.6–0.7% over replayed MXFP8. See [GPU 0](fbdet0.json), [GPU 1](fbdet1.json) and [fill trace](fbtrace.json). Disabling only the extra fills gives the main tables. Final FP32 master hashes per policy matched across cards and fill settings. Compact O and ordinary NV projections also shared the same master hash.
* Each pair starts from the same seed 711, token sequence, compiled fullgraph forward and fused AdamW optimizer. Replay uses capturable AdamW. The graph covers the forward, backward, master gradient conversion, clipping, optimizer and BF16 parameter update. Both paths copy the next input to a fixed buffer before the step. Compilation, capture, validation, logging and state comparison are excluded. Peak allocation includes all ten resident runners.
* Compared BF16 parameters, FP32 masters, step counters, both moments and CUDA RNG exactly after 8 warmups, after 3 verification updates and after all 139 updates per path. The three verification losses and norms also matched exactly. All five policies passed on both GPUs. Timings alternate in ABBABAAB, BAABABBA, BAABABBA, ABBABAAB order, with rotating policy order and four seconds between groups.
* These measurements cover a fixed shape, AdamW and one training seed. Whole-step replay includes other model work. Individual forward and backward speed gates still use the [layer scorecard](../coverage.csv). The profiling runner does not change the training defaults.

[Reproduction](reproduce.md#dense-dispatch) · [Runner](../../../benchmarks/profile_eden_factorial.py) · [Trace analysis](../../../benchmarks/report_eden_dispatch.py)
