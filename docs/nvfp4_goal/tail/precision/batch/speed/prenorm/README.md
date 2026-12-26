# QKV without a saved normalized BF16 activation

[Method and reproduction](protocol.md) · [Previous fullgraph results](../compiled.csv)

The QKV input can be packed in the RMSNorm epilogue and discarded after the forward GEMM. For dW, reuse the residual and FP32 inverse RMS to reconstruct the normalized values inside the token-axis quantizer. This removes one BF16 matrix per block. It also preserves independent scales for forward and dW. This is a benchmark-only decoder change.

## Fullgraph Muon training on RTX 5090

| Model and tokens | Format | Old → new step, ms | New p95 / p99, ms | New targets/s | Old → new peak, MiB |
|---|---|---:|---:|---:|---:|
| [D512 × 16, 8K](model/d512-m8-1.json) | MXFP8 | 22.73 → 22.62 | 22.70 / 22.73 | 362,081 | 2,971 → 2,842 |
| D512 × 16, 8K | NVFP4 | 19.38 → 19.26 | 19.32 / 19.36 | 425,392 | 2,717 → 2,584 |
| [D1024 × 8, 32K](model/d1024-m32-0.json) | MXFP8 | 97.92 → 97.30 | 97.49 / 97.63 | 336,789 | 11,042 → 10,495 |
| D1024 × 8, 32K | NVFP4 | 75.37 → 74.75 | 74.97 / 75.04 | 438,377 | 9,778 → 9,263 |

The NVFP4/MXFP8 throughput ratios are **1.175×** and **1.301×**. The slowest groups were 1.174× and 1.299×. Both cases missed the 1.30× floor across all groups. Both precisions benefited. The measured whole-step changes against the previous run are below 1%. The principal benefit is peak memory. Saved BF16 matrices alone account for 128 MiB and 512 MiB respectively. Peak allocation also depends on the compiler's buffer lifetimes and scratch.

The decoder and loss use fullgraph Torch compilation. Backward is generated with AOTAutograd. Each step includes the regular batched Muon optimizer and clipping in CUDA Graph replay. Each timing sample averages three updates and each format has 16 samples after five initial updates. The four initial compiled versus eager gradient cosines were at least 0.99969. Data, starting weights, schedules and CUDA RNG matched the previous run. This check does not establish convergence.

## Isolated prenorm plus QKV

All times are medians in microseconds. Each cell compares the previous Inductor path with the new backward reconstruction on matched inputs. The joint durations are measured separately from the individual medians.

| Workload | Format | Forward | Backward | Combined | Speed |
|---|---|---:|---:|---:|---:|
| [D512, 8K](stage/d512-m8-1.json) | MXFP8 | 38.73 → 36.34 | 106.72 → 103.20 | 145.45 → 139.45 | 1.043× |
| D512, 8K | NVFP4 | 24.38 → 22.16 | 72.50 → 78.26 | 96.89 → 100.36 | 0.965× |
| [D1024, 32K](stage/d1024-m32-0.json) | MXFP8 | 462.41 → 408.00 | 1337.01 → 1341.54 | 1799.75 → 1749.89 | 1.028× |
| D1024, 32K | NVFP4 | 265.52 → 220.64 | 909.65 → 911.65 | 1176.94 → 1134.49 | 1.037× |

At D512 NVFP4 the fastest isolated option kept a BF16 copy alongside the packed forward input at 94.65 µs combined. Reconstructing costs about 6 µs more per block there. For D1024, reconstruction beat keeping the BF16 copy in every paired group for both formats.

Moving the token-axis pack into forward helped backward but incurred a similar cost upfront. At D1024 NVFP4 that changed forward from 220.65 to 278.33 µs and backward from 914.04 to 859.31 µs. The prepacked transpose alone would retain another 288 MiB across eight layers for NVFP4 or 528 MiB for MXFP8. The measured timing difference does not justify that cost here.

The saved tensor hooks confirmed that reconstruction retains only one FP32 vector beyond the residual and parameter references. Both no-copy variants matched outputs, all three gradients and RNG exactly against the separate pack using the same warp reduction on two changed inputs per shape and format. The original Inductor reduction differs slightly. The maximum measured relative L2 change across those outputs and gradients was 0.028%.
