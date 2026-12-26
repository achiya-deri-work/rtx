# E32 backward with direct MS-EDEN maxima

Keep the [previous optimizer-prepared schedule](../README.md) for 8K training. The 1.35× target for each direction had already passed. Direct maxima made backward faster in all 32 groups across both sizes, but the 8K optimizer window grew enough to erase the saving. At 4K the new schedule saved 0.24–0.36% on the complete isolated update. This remains a benchmark experiment.

| Tokens | GPU | Backward µs, previous → direct | Forward / MX | Backward / MX | Full update / MX | Update gain over previous |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 0 | 73.95 → 72.67 | 1.453× | 1.200× | 1.120× | +0.36% |
| 4,096 | 1 | 72.18 → 71.74 | 1.446× | 1.169× | 1.111× | +0.24% |
| 8,192 | 0 | 127.97 → 124.89 | 1.451× | 1.440× | 1.219× | −0.06% |
| 8,192 | 1 | 124.29 → 121.38 | 1.441× | 1.466× | 1.227× | −0.17% |

All six reference products use MXFP8. Both NVFP4 paths prepare both weight layouts in AdamW. This measures D512, E32, H128, top four with preassigned routes, full FP32 upstream gradients and clipping. It excludes the router, shared expert and rest of the decoder. [Full E128 training results](../../../../../../holdout/README.md) use a different model and recipe.

## Where the time went

The two-launch scale scan reread the corrected BF16 values the paired derivative had just emitted. The [CuTe experiment](../../../../../../../../../../benchmarks/situ_adjoint_peaks.py) clears two FP32 words in the hidden GEMM, combines each half's maxima across eight warps and publishes one unsigned maximum per block per half and orientation. The producer and consumer grids run sequentially on the caller stream. The hidden GEMM also changes from K128 to K256 with 128 grid blocks. The measured gain covers both changes. Publishing per warp instead slowed the [screen](screens.csv). No reduction moved to AdamW. Both dW rotations use current examples, and the MS-EDEN fit uses live gradients.

The [backward traces](windows.csv) show 17 → 15 launches. At 8K the interval from the first hidden or down dW launch to the next operand kernel fell from 35.38 to 31.07 µs on GPU 0 and 34.72 to 30.51 µs on GPU 1. Two same-stream timestamps in the original GPU 1 trace overlap by 32 ns. The audit tolerates that difference and preserves raw times.

At 8K the optimizer stage grew from 128.73 to 132.07 µs and 127.73 to 130.78 µs. Separate profiler replays with all three graphs resident show Torch's gradient norm main kernel rising from 7.98 to 12.03 µs on [GPU 0](apclip0.json) and 11.62 to 13.86 µs on [GPU 1](apclip1.json). The two weight-update kernels together changed by under 0.4 µs per GPU. This localizes the extra latency. Its physical cause is unresolved. The [earlier buffer control](../../../../../../banks/e32/README.md) found similar sensitivity to allocation.

[Protocol](protocol.md) · [Group ratios and percentiles](timing.csv) · [Balanced medians](balanced.csv) · [Reproduction script](reproduce.sh)

The [replay tests](../../../../../../../../../../tests/test_situ_adjoint_peaks.py) compare code bytes, scales, route gradients and maxima against the separate scan, including zeroing after a large gradient. The paired runs checked three changing updates with synchronized RNG, exact states at group boundaries and range flags. Timings use two graph construction orders per GPU, four interleaved groups per order, four observations per arm per group and six updates per observation. The optimizer traces are separate diagnostics. Run the script with Bash from the repository root or rebuild the tables with `python -P -m benchmarks.report_situ_adjoint_peaks`.
