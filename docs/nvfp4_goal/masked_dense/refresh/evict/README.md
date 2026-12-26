# L2 eviction hints for dense SiTU backward

The opt-in `paired_evict` schedule marks the reads of FP32 dHidden and saved BF16 gate/up pairs with an L2 evict-first hint. Both gradients consume the values in the same kernel. The hint lets other data compete for the space sooner. It leaves the packing, arithmetic, scratch size and RNG stream unchanged. The experiment measures the effect of the hint on time. It does not measure eviction or hit rates.

## Full bidirectional training

For each row the three arms use the [same protocol](../README.md#reproduce), seed 741, 8,192 positions per step and 524 updates. Both precisions batch the independent Muon solves. D512 uses its original plans and D1024 uses the retuned plans. Only the derivative cache hint changes between the two NVFP4 arms. Time includes the optimizer. Each speed ratio uses four paired groups and each time is the median of 16 windows of 32 updates.

| Recipe | MXFP8 ms | NVFP4 ms | With hint ms | Gain vs NVFP4 | With hint vs MXFP8 |
|---|---:|---:|---:|---:|---:|
| [D512 AdamW](evict512adamw.json) | 6.432 | 5.066 | 5.030 | 0.69% | 1.279× |
| [D512 Muon](evict512muon.json) | 8.148 | 6.818 | 6.762 | 0.86% | 1.205× |
| [D1024 Muon](evict1024muon.json) | 31.971 | 25.654 | 25.451 | 0.81% | 1.256× |

All 12 timing groups favored the hint. None reached 1.30× MXFP8. The remaining NVFP4 time savings needed at these median control times are 0.08, 0.49 and 0.86 ms respectively. All 524 training records matched each precision's archived trajectory. The two NVFP4 arms also matched RNG, optimizer state and validation exactly at steps 12, 140, 268, 396 and 524. The [longer three-seed loss comparison](../../../masked_penalty.md) still applies to the original schedules.

## How the schedule was chosen

The [D512](adj0.json) and [D1024](adj1.json) screens each compared 13 compiled SiTU layer variants. Labels encode rows, evict-first, dW unrolling, PTX pairs, BF16 decode and panel height. All challengers used the corrected reciprocal math from the expert kernel. Outputs and gradients matched the original byte for byte across three changed inputs including zero rows. RNG states matched. The best schedule used 32 rows, evict-first and unrolled dW. It beat the incumbent by 3.39% and 8.63% in isolated backward, and 2.36% and 5.60% over both phases. In those two files the timing helper labels the incumbent NVFP4 arm `mx` and the challenger `nv`. Both are NVFP4.

Corrected math alone showed no clear gain. For that reason the registered schedule keeps the original dense arithmetic and changes only the cache hint. The full training table above measures this version. The `evict64` bundle pairs the hint with the existing wide partner tile. The derivative choice can also mutate independently. Changing the dense RHT16 search space invalidates previous tuning entries for affected contexts.

The 32-trial searches at [D512](tuneevict512.json) and [D1024](tuneevict1024.json) tried the hint on trials 7 and 6 respectively. All 64 trials passed. Both winners used the hint and immediate cache lookup returned the same plans with zero trials. Tuning preserved RNG. Each winner changed one other option relative to the table. D512 selected split-four down dW and D1024 selected K128 down. The training equality checks apply only to the hint by itself.

## Reproduce

Use the parent environment and a fresh output directory `b`. Run commands on each board sequentially.

```bash
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.probe_dense_adjoint 512 "$b/adj0.json"
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.probe_dense_adjoint 1024 "$b/adj1.json"
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.compare_dense_evict 512 adamw "$b/evict512adamw.json"
for width in 512 1024; do
    CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.compare_dense_evict "$width" muon "$b/evict${width}muon.json"
    CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.probe_dense_adjoint "$width" "$b/tuneevict$width.json" --tune
done
```
