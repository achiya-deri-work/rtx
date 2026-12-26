# E32 at 8K with fused shared and routed output

[Timing windows and percentiles](updates.csv) · [Protocol and reproduction](protocol.md) · [Whole-update scorecard](../../../bidi_targets.csv)

The residual-only schedule folds the shared SiTU and skip additions into the routed reduction. On the two HOME 5090s it improved NVFP4 by 0.61–0.71% and MXFP8 by 0.23–0.43% over their live controls. The version with RMSNorm also saves the FP32 inverse RMS and produces the normalized input of the next projection. It improved MXFP8 further. The NVFP4 difference between the two versions was below 0.1% in paired complete-update timing on each board.

## Complete updates

| Board and optimizer | Fusion | MXFP8 ms | NVFP4 ms | NVFP4 speedup | Time to save for 1.25× |
|---|---|---:|---:|---:|---:|
| [0 AdamW](ematch0.json) | Neither | 9.688 | 8.106 | 1.1956× | 356 µs |
| 0 AdamW | Residual | 9.650 | 8.042 | 1.1999× | 321 µs |
| 0 AdamW | Residual and RMSNorm | 9.636 | 8.047 | 1.1970× | 338 µs |
| [1 Muon plus AdamW](ematch1.json) | Neither | 11.296 | 9.808 | 1.1516× | 771 µs |
| 1 Muon plus AdamW | Residual | 11.284 | 9.747 | 1.1572× | 719 µs |
| 1 Muon plus AdamW | Residual and RMSNorm | 11.252 | 9.749 | 1.1538× | 748 µs |

All four matched precision and schedule combinations improved over their own controls in all four timing groups on each board. None reached 1.25×. Pairing the fastest observed schedule for each format within the same run gives 1.1980× on AdamW and 1.1532× on Muon. That comparison selects schedules after measurement. The scorecard compares identical schedules to keep the attribution clear.

Use the residual-only path as a simple candidate for E32 and keep the full norm fusion as an alternative. These are benchmark-only Torch 2.15 graph rewrites. The masked training recipe and public defaults remain unchanged. The [NVFP4 screen on GPU 0](eskip0.json) and [GPU 1](eskip1.json) tested four vector schedules. A second screen on [GPU 0](efold0.json) and [GPU 1](efold1.json) repeated the four-value vector and tested three RMSNorm block sizes. Those screens kept the previous MXFP8 schedule fixed, so use the matched table for precision comparisons.

Every arm reproduced its own precision's 524 archived training readings for seed 741. At the five checks each candidate matched its own live control's held-out scores, RNG and optimizer state. This establishes replay equivalence for these schedules. The [learning gap between formats](../../../masked_penalty.md) remains open.

## Remaining work

The [earlier backward attribution](../gradient_reuse/README.md#backward-preparation) charges 209–216 µs per update to SiTU derivatives and 249–256 µs to packing and scaling projection gradients. Each exceeds the measured forward savings here. At 1.25×, an identical 100 µs improvement to both paths only reduces the remaining gap by 20 µs. Prioritize shortening the NVFP4 gradient preparation paths while preserving stochastic draws.
