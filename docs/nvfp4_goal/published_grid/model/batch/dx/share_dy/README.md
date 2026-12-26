# E128 SiTU output gradient reuse

[Update timings](steps.csv) · [32K run](new32.json) · [64K run](new128.json) · [Reproduction](protocol.md)

**Reusing the BF16 gradient improved NVFP4 throughput by 2.1% at 32K and 1.8% at 64K.** The same optimization helped MXFP8 by 0.5% and 0.6%. Both full updates still fall short of 1.30×.

These are four-block causal decoders with D768, 12 heads of 64, 512 targets per sequence, BF16 attention, 128 routed SiTU experts of width 128, top-4 routing, a shared expert and Muon plus AdamW. Each run pairs the two precisions on one HOME RTX 5090. Original and modified runs are separate. The speedups divide the paired MXFP8 and NVFP4 median times. Times include optimizer work.

| Tokens | MXFP8 ms | NVFP4 ms | NVFP4 targets/s | F+B | Full step | Group range |
|---|---:|---:|---:|---:|---:|---:|
| [32K original](../banks/scale/profile/fused32.json) | 41.10 | 33.14 | 988,678 | 1.310× | 1.240× | 1.237–1.244× |
| 32K shared | 40.91 | 32.47 | 1,009,174 | 1.336× | 1.260× | 1.256–1.264× |
| [64K original](../half/final128.json) | 77.70 | 61.87 | 1,059,274 | 1.294× | 1.256× | 1.256–1.257× |
| 64K shared | 77.26 | 60.75 | 1,078,735 | 1.318× | 1.272× | 1.271–1.272× |

Within each precision, all 524 training observations and five validation checks matched the original run at each size. This checks the implementation change. The two precisions still have different learning trajectories. Reaching 1.30× at the observed MXFP8 times requires another 1.00 ms at 32K or 1.32 ms at 64K.

## Where the time goes

The [earlier timing check](../banks/README.md#direct-measurement-of-gaps) found 9.44 µs per NVFP4 update outside replay in the 32K GPU timer. It excludes validation and printing. In the new 32K measurements, the optimizer including clipping takes 7.19 ms for MXFP8 and 7.17 ms for NVFP4. All 128 expert banks receive assignments. This cost grows with the number of layers.

The [benchmark pass](../../../../../../../benchmarks/situ_share_dy.py) removes an immediate BF16 → FP32 → BF16 round trip at known read-only SiTU consumers. Inductor previously wrote three identical 96 MiB BF16 outputs per layer on NVFP4 at 64K. Reusing the original eliminates 1.5 GiB of logical reads and writes per update across the four layers. MXFP8 can reuse the BF16 input for the shared SiTU backward while retaining the required FP32 copy for routed experts. Logical traffic counts exclude cache effects.

Across 12 profiled updates per format, the [original trace](../half/new64.csv) showed 1.079 ms per NVFP4 update for the four redundant copy launches. The [new trace](cast64.csv) has none. The MXFP8 conversion kernel fell from 1.032 to 0.691 ms. Both replays reproduced the first 24 training records. The pass is opt-in and scoped to the paired experiment.
