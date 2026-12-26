# Trained E128 prefill

The [routed weight-scale comparison](row/README.md) tested independent 1×16 scales at unchanged snapshot storage. Keep square scales after the six-checkpoint E32 transfer check.

**Short prefill update.** The [16-row expert schedule](short/README.md) supersedes the 128 and 512 token latency rows below. It gained 3.95–5.58% over previous NVFP4 on both checkpoints and preserved the validation scores.

In the [E128 expert placement study](experts/README.md), switching the final shared and routed experts plus final QKV to MXFP8 recovered 33–46% of the prefill loss gap at 4K–8K. This added 18.19 MiB and 2.85–3.57% latency over NVFP4 while retaining 1.103–1.143× the throughput of full MXFP8. This result covers one checkpoint per optimizer.

In the [E128 projection placement study](projections/README.md), using MXFP8 only for final QKV captured 70–92% of the final attention pair’s loss improvement at 4K–8K. Latency increased 1.17–1.59% on these two checkpoints. Using MXFP8 for all attention projections improved accuracy in all ten comparisons and cost 7.73–10.36% latency at 4K–8K. Keep both choices experimental.

[Reproduction](protocol.md) · [Paired latency](latency.csv) · [Quality and setup](scores.csv) · [Trial counts and bank timings](trials.csv)

This study covers batched causal prefill from token IDs through logits on two HOME RTX 5090s. Each checkpoint has 165,584,904 parameters, four D768 blocks, 12 heads of width 64, a tied 257-class head, 128 routed H128 SiTU experts per layer, top-four routing and one shared H512 expert. Both checkpoints trained with NVFP4 linears and FP32 routing. GPU 0 uses AdamW and GPU 1 uses Muon plus AdamW. Each repeat matched its complete 3,000-update training history and final validation before conversion. Compare formats within each checkpoint.

The packed paths change QKV, O, shared and routed projections together. All use BF16 attention with QK normalization and FP32 rotary tables. BF16 uses Torch expert products. The frozen MXFP8 shared and routed paths are benchmark controls. We use one balanced pool per batch. A request can therefore depend on which other samples share its pool. These results do not qualify incremental decoding or independent request serving.

## Full-model latency

Times are medians in milliseconds for 16 observations per arm, each averaging 16 CUDA Graph replays. Speedups are medians of four paired ratios. A value above 1 favors NVFP4. The reuse column compares the same NVFP4 kernels with input reuse enabled and disabled. Its control uses separate input preparation. The raw records include p95, p99 and all four group ratios.

| Checkpoint | Tokens | NVFP4 ms | MXFP8 ms | BF16 ms | vs MXFP8 | vs BF16 | Reuse |
|---|---:|---:|---:|---:|---:|---:|---:|
| AdamW | 128 | 1.065 | 1.061 | 1.214 | 0.997× | 1.133× | 1.013× |
| AdamW | 512 | 1.256 | 1.281 | 1.364 | 1.019× | 1.086× | 1.008× |
| AdamW | 2,048 | 1.630 | 1.837 | 1.988 | 1.127× | 1.225× | 1.012× |
| AdamW | 4,096 | 2.045 | 2.422 | 2.857 | 1.185× | 1.397× | 1.006× |
| AdamW | 8,192 | 3.223 | 3.671 | 4.589 | 1.138× | 1.424× | 1.016× |
| Muon | 128 | 1.314 | 1.283 | 1.321 | 0.977× | 1.010× | 1.009× |
| Muon | 512 | 1.437 | 1.474 | 1.592 | 1.027× | 1.108× | 1.010× |
| Muon | 2,048 | 1.872 | 1.976 | 2.202 | 1.056× | 1.175× | 1.016× |
| Muon | 4,096 | 2.226 | 2.603 | 2.985 | 1.169× | 1.340× | 1.007× |
| Muon | 8,192 | 3.417 | 3.924 | 4.793 | 1.148× | 1.402× | 1.016× |

MXFP8 won the 128-token comparison on both cards. With four live assignments per expert at that size, NVFP4 still pays for 128-row physical tiles. The first full tile per expert occurs at 4,096 tokens, where NVFP4 had its largest lead over MXFP8.

All four layers selected input sharing at every size on both GPUs. Disabling sharing while retaining the selected kernels reduced throughput in all 40 timing groups. The full model gained 0.63–1.64% in the median comparisons. At 8,192 tokens, the isolated fixed-route expert bank gained about 5.7%. Graph output hashes and validation statistics matched the separate path. Use `rtx.inference(tune_shared_input=True)` to evaluate this option on new workloads. The default stays off.

## Held-out next-byte prediction

Each 512-token length uses 524,288 targets and the 128-token prefix uses 131,072. The loss units are nats and accuracy is a percentage. Each row uses identical weights and input windows across formats.

| Checkpoint | Tokens | NVFP4 loss | MXFP8 loss | BF16 loss | NVFP4 acc | MXFP8 acc | BF16 acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| AdamW | 128 | 0.74507 | 0.74255 | 0.74221 | 76.496 | 76.540 | 76.588 |
| AdamW | 512 | 0.64004 | 0.63820 | 0.63796 | 79.776 | 79.825 | 79.827 |
| AdamW | 2,048 | 0.63731 | 0.63567 | 0.63553 | 79.842 | 79.880 | 79.892 |
| AdamW | 4,096 | 0.63661 | 0.63507 | 0.63486 | 79.867 | 79.921 | 79.931 |
| AdamW | 8,192 | 0.63650 | 0.63495 | 0.63484 | 79.864 | 79.902 | 79.912 |
| Muon | 128 | 0.71214 | 0.70825 | 0.70827 | 77.747 | 77.898 | 77.897 |
| Muon | 512 | 0.59837 | 0.59576 | 0.59536 | 81.127 | 81.190 | 81.191 |
| Muon | 2,048 | 0.59249 | 0.59014 | 0.58979 | 81.198 | 81.257 | 81.260 |
| Muon | 4,096 | 0.59092 | 0.58893 | 0.58856 | 81.201 | 81.278 | 81.287 |
| Muon | 8,192 | 0.59095 | 0.58881 | 0.58840 | 81.214 | 81.271 | 81.284 |

Against MXFP8, NVFP4 increased loss in all ten comparisons. At 4,096–8,192 tokens the loss penalty was 0.0015–0.0022 and accuracy declined by 0.038–0.077 percentage points. At 128 tokens the largest accuracy decline was 0.150 percentage points. Two checkpoints cannot establish a general bound.

The first layer's six packed MXFP8 expert schedules each matched the dynamic training reference at every size with fixed routing. CUDA Graph replay matched the compiled model exactly after changing inputs and after timing. Compilation itself changed logits. On the first batch of each shape, maximum relative L2 differences from eager were 5.14% NVFP4, 3.75% MXFP8 and 3.72% BF16. The scores above use compiled execution throughout.

## First use and reload

The model tensors total 94.3 MB in NVFP4, 171.7 MB in MXFP8 and 331.7 MB in BF16. Runtime workspaces and graph storage are additional. Each row gives preparation time and sums the first eager calls across five shapes. Reload uses another process and the same journal. Compile time sums the initial compiled calls in that process. Model order reverses between boards, so later calls can benefit from compiler caches. Cold costs reflect these specific runs.

| GPU | Format | Prepare s | First calls s | First calls after reload s | Compile s |
|---|---|---:|---:|---:|---:|
| 0 | NVFP4 | 1.13 | 82.08 | 28.46 | 14.89 |
| 0 | MXFP8 | 0.46 | 246.49 | 14.42 | 11.20 |
| 0 | BF16 | 0.004 | 3.23 | 3.23 | 11.41 |
| 1 | NVFP4 | 1.41 | 69.06 | 15.59 | 12.09 |
| 1 | MXFP8 | 0.46 | 238.73 | 13.78 | 11.86 |
| 1 | BF16 | 0.003 | 17.68 | 15.02 | 17.32 |

Each card recorded 117 NVFP4 and 670 MXFP8 trials under the extensive policy, including 640 MXFP8 projection candidates. The legal search spaces differ. Both reloads reproduced eager fingerprints, model tensor sizes and selected expert plans without modifying the journals. Warm representative shapes ahead of latency-sensitive use.

[AdamW setup](setup0.json) · [AdamW replay](timing0.json) · [Muon setup](setup1.json) · [Muon replay](timing1.json)
