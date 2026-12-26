# Direct seed reuse in E128 training

Retain the [32K control protocol](../neighbors/protocol.md), ordinary NVFP4 4/6, and all [corrected schedules](../README.md). Use seeds 711–713 in their original order. Use GPU 1 for Muon with AdamW on other parameters and GPU 0 for AdamW alone. Do not tune the learning rate, schedules or data order. Reuse the [ordinary controls](../neighbors/performance.csv) for the six sustained comparisons. The independent interleaved measurements compare full updates at seed 711.

At the Inductor post-gradient pass, preserve the original seed tensor, lookup ordinals, sign draws, scale indices and stochastic rounding rule. Replace only the materialization of the FP32 scale uniforms in QKV, O, shared and routed SiTU. Reject a missing transform. Test byte agreement under graph replay before accepting speedups. For each optimizer and seed require exact equality of every training loss, accuracy and gradient norm and every native and common BF16 validation pair through update 3,000. Check the shared prefix of both extended histories. Reject nonfinite final state.

Report fixed-token time and steady 100-update windows after the untimed first 100 updates. Repeat the five late time budgets from the corresponding MXFP8 runs within 0.2%. Report setup and allocator peaks separately. Use the same frozen endpoint margins. Count six independent runs. Do not count the earlier identical trajectories as additional seeds.

Run from the repository root with the [same environment](../../../protocol.md). Set OUT to a fresh directory. Each training process owns its card. Run the report once after both finish.

```bash
python -m benchmarks.train_situ_projection_rng "$opt" --out "$OUT"
python -m benchmarks.report_situ_projection_rng --out "$OUT"
```
