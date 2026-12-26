# E128 wall time through validation and logging

In the [shared and routed gradient follow-up](shared_dx/README.md), the paired wall medians reached 1.303× with Muon and 1.335× with AdamW at the same validation frequency. One of the four Muon groups remained just below target.

[Protocol](protocol.md) · [Training and wall times](timing.csv) · [Validation](validation.csv) · [Muon](muon.json) · [AdamW](adamw.json) · [Step boundaries](../../../transfer/README.md)

**The training speedup survives metric collection. Full validation every 100 updates puts Muon just below 1.30×.** Each arm runs the four-block E128 decoder at 32,768 training targets per update and scores the same 524,288 held-out targets in MXFP8. The final clock includes a flushed local log line.

| Optimizer | GPU training | Through host readback | Including validation and print | Four wall ratios | MXFP8 → NVFP4 training targets/s including validation |
|---|---:|---:|---:|---|---:|
| Muon | 1.31288× | 1.31285× | 1.29154× | 1.287, 1.290, 1.293, 1.294 | 794k → 1,029k |
| AdamW | 1.34663× | 1.34652× | 1.32237× | 1.318, 1.321, 1.323, 1.323 | 844k → 1,123k |

Ratios use the median of four interleaved group ratios. Rates divide training targets by total measured wall time. Each training format contributes 16 blocks per optimizer. We retained the 659 ms AdamW MXFP8 validation at update 200. This outlier particularly affects the ratio of total times, reported separately in the CSV.

Each held-out pass typically took 202–206 ms. The remaining time outside GPU training and validation averaged 14–20 µs per update, including clock and allocator queries. The [earlier phase breakdown](../../../transfer/README.md) separately measured gaps between graphs and the cost of clipping and optimizer work.

Seed 711 ran to update 1,700 on the original RTX 5090 for each optimizer. The first 100 updates warm both paths. The histories and all 68 primary validation means matched their archives. These are repeats of existing training trajectories. Data was resident on GPU. Setup, pauses between groups, checkpoints, network logging and secondary diagnostics are outside the measured intervals.

## Sensitivity to validation frequency

Holding log frequency at every 100 steps, [amortizing only the observed evaluation duration](estimates.csv) projects Muon at 1.302× for validation every 200 updates and 1.305× every 300. At 200 one of four groups still falls short. At 300 all four clear 1.30×. These are estimates using the original 100-step blocks. The measured result remains 1.292× including the full evaluation every 100 updates.

## Validation memory

Disabling gradients reduced incremental peak allocation from 4,358–4,359 MiB to 820–821 MiB. Median times changed by less than 1 ms. However, loss changed in 1,087 of 1,088 batch comparisons, accuracy in 1,062, and mean loss in all 68 comparisons. Maximum per-batch shifts were 0.00144 loss and 0.165 percentage points accuracy. Keep the original compiled validation for score comparisons. See the [residual rounding probes](residual/README.md).

## Reproduce

Use the [live validation environment](../README.md), with the repo on the Python path and a fresh output directory. Run each optimizer on its original device. The report checks source and control hashes, training histories, validation pairs, timing boundaries and interleaving.

```sh
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_situ_live_loop adamw --out "$out"
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_situ_live_loop muon --out "$out"
python -m benchmarks.report_situ_live_loop --out "$out"
```
