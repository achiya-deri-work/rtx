# Relative updates in routed Muon

Use the [exact RMS cohort](../exact/protocol.md) and the same [fused CuTe implementation](../cute/protocol.md) on HOME 0 for 4,096 and HOME 1 for 8,192 tokens. Train 1,000 steps in each precision with seeds 731–733. Replay 100 steps of seed 731 on unchanged rates and require identical records. Reuse the archived control trajectories. All stochastic draws, plans, decay, clipping and data must match the controls. Only routed LR after normalization changes. No selection by the autotuner on learning metrics.

Each logical matrix has the same number of entries. Set r = 1/√12 from the six-block down initializer and b = √((2+r²)/3) = 5/6. The factors below multiply the optimizer LR of 0.0003 after independent direction normalization to RMS 0.2. The first factor applies to gate and up independently and the second applies to down.

| Rule | Gate and up | Down | Total RMS multiplier |
|---|---:|---:|---:|
| exact | 1 | 1 | 1 |
| relative | 1/b | r/b | 1 |
| reduced | b | b | b |
| down | 1 | r | b |

The primary comparison is relative vs exact at 8K. The other equal-energy contrast is down vs reduced. Check step 1, 10, 100, 500 and 1,000 decay-adjusted FP32 master changes. Relative refers to initialization, with fixed factors throughout training. For each seed use native late loss averaged at steps 800, 900 and 1,000. Report the paired difference and the change in the NVFP4 minus MXFP8 gap. A candidate for longer confirmation must improve mean NVFP4 loss and reduce the gap without worsening MXFP8 loss. Check both batch sizes, common BF16 evaluation, accuracy and endpoint separately. These are short diagnostic runs on three shared seeds.
