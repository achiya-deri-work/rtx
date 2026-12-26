# E128 at 32K with two weight packing policies

**Moving expert weight packing into the optimizer explains little of the E128 throughput advantage.** Even with fresh NVFP4 weights, seven of eight timing groups exceeded 1.30× full MXFP8. The lowest Muon group was 1.295×. All eight with optimizer packing exceeded 1.30×.

| Optimizer | MXFP8 ms | Fresh NVFP4 ms | Prepared NVFP4 ms | MX to fresh | MX to prepared | Prepared over fresh |
|---|---:|---:|---:|---:|---:|---:|
| AdamW | 37.220 | 28.259 | 27.620 | 1.318× | 1.347× | 1.021× |
| Muon + AdamW | 39.419 | 29.926 | 29.920 | 1.314× | 1.318× | 1.004× |

AdamW improved in all four groups. Muon improved in three and the pooled median gain was only 0.02%. Treat the Muon difference as inconclusive. Setup memory and latency depend on graph construction order.

Fresh uses current optimizer maxima to pack both directional layouts in forward. Prepared uses the grouped optimizer writeback, delayed outer factors and checked range on every replay. These choices also change rounding. Neither uses the fresh square packing of the [component scorecard](../../coverage.csv). Validation loss after 524 updates was 0.49815 fresh and 0.49814 prepared for AdamW, and 0.49017 and 0.49397 respectively for Muon. This one-seed test measures performance. Use the [longer study](../README.md) for learning.

## Reproduce

Use the [E128 environment](../protocol.md) and seed 741. Run each command on its designated idle card with a fresh output path. The MXFP8 and prepared runs must reproduce their archived histories through step 524. The harness checks identical initialization and held-out data, equal NVFP4 RNG states, current peak summaries, finite metrics and zero range repairs.

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_masked_updates 0 /tmp/packing0.json
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_masked_updates 1 /tmp/packing1.json
python -m benchmarks.report_masked_updates
```

The report reads the archived [AdamW](packing0.json) and [Muon](packing1.json) runs. Each pair follows ABBABAAB, BAABABBA, BAABABBA, ABBABAAB on GPU 0, complemented on GPU 1. Four seconds separate groups. After 12 warmups each sample times 32 consecutive updates including metric readback. Each phase event samples the last update in a window. [Latency and incremental memory](latency.csv) gives percentiles of 16 windows per arm. [Speedups](pairs.csv) use the reciprocal median group time ratio, with pooled estimates alongside.
