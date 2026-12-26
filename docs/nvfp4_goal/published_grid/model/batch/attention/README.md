# Attention in the H128 decoders at 32,768 tokens

[Step timings, memory and scores](times.csv) · [Precision ratios](ratios.csv) · [QKV gradient preparation](preparation.csv) · [Parent comparison](../README.md)

[Aligned-head and prenorm follow-up](../prenorm/README.md) improved both models by another 2.7–3.7% at 32K.

## What changed

The original decoder uses Inductor for QK RMSNorm and interleaved RoPE. The paired version processes Q and K together in CuTe. It uses compact FP32 sine and cosine tables, FP32 arithmetic and explicit BF16 boundaries after normalization and rotation. V remains a strided view of the QKV output. The backward computes the inverse rotation and norm gradient and reduces partial affine gradients. All runs use the ordered tied embedding with an FP32 gradient input. Pairing changes rounding and reduction order relative to the original compiled path.

Each experiment compares full MXFP8 against NVFP4 for the four blocks' QKV and O projections, routed experts and shared SiTU. Both arms use the same attention core per row. They reuse the [previous schedules](../README.md), including optimizer-published NVFP4 maxima, narrow expert panels, the original O schedule, wide selection, striped column reduction, five-step Muon and AdamW. The two models use different boards. Compare formats within a model.

| Variant | QK processing | Attention core in both arms | Deterministic algorithms | NVFP4 dQKV |
|---|---|---|---|---|
| original | Inductor | BF16 SDPA | On | Separate |
| det | Paired | BF16 SDPA | On | Separate |
| sdpa | Paired | BF16 SDPA | Off | Separate |
| mx | Paired | RTX MXFP8 | Off | Separate |
| packed | Paired | BF16 SDPA | On | Fused |

For each row the precision arms run in one process on the same GPU. We timed 16 groups of 32 updates per arm, interleaved in four blocks with four-second gaps. E128 uses ABBABAAB, BAABABBA, BAABABBA, ABBABAAB and E64 reverses the labels. P50, p95 and p99 describe the 16 group means. Each step includes the training input copy, forward, loss, backward, clipping, optimizer, weight refresh and metrics. Phase medians use separate CUDA Graph captures. Setup, search and validation are excluded. Setup memory is the peak extra allocated on constructing and warming each arm. Cross-row comparisons use separate processes and are sensitive to machine conditions. Small changes across rows are inconclusive.

All runs start from the same initial parameters per model, seed 711 and identical ordered TinyStories batches of 64 causal windows of length 512. Each arm takes 524 updates with five held-out checks including step 12. These single-seed results screen for regressions. They cannot establish long-run convergence.

## Attention precision

The [E64](plan64.json) and [E128](plan128.json) searches tested 31 challengers each against their baseline before compilation using RTX thorough tuning. Both chose the same five schedule indices, 2, 18, 2, 12, 0. The tuner received contiguous Q and K and a V token stride of three model widths, with all 64 sequences in the profile. The atomic dQ path requires nondeterministic algorithms. Its matched comparison is sdpa versus mx.

| Model with NVFP4 projections and SiTU | BF16 SDPA → RTX MXFP8 targets/s | Forward ms | Backward ms | Final loss | Accuracy |
|---|---:|---:|---:|---:|---:|
| E64 D1024 top-8 | 675,578 → 675,572 | 15.62 → 16.01 | 26.54 → 26.13 | 0.88720 → 0.88567 | 72.27% → 72.31% |
| E128 D768 top-4 | 870,902 → 873,281 | 12.81 → 13.03 | 17.73 → 17.36 | 0.91672 → 0.92074 | 71.55% → 71.33% |

The complete step changed by less than 0.3% on both models. The backward improvement came with a forward cost. At this sequence length the result supports keeping the deterministic BF16 control. It does not predict the trade-off at longer sequence lengths.

## Inverse rotation and gradient packing

The [gradient kernel](../../../../../../benchmarks/d512_rotary.py) now accepts 12 and 16 heads alongside the existing eight. The [decoder binding](../../../../../../benchmarks/situ_h128_rotary.py) uses eight iterations of affine gradient accumulation in the same order as the paired BF16 control. It writes the two MS-EDEN orientations directly from the local tile after the same BF16 rounding. V uses a separate tile. The following kernel still rounds the two sets of scales stochastically and prepares the weight and activation columns. The old path wrote a dense BF16 dQKV and reread it. At 32K tokens that removes 384 MiB of logical traffic per E64 block and 288 MiB per E128 block. These are logical byte counts derived from tensor shapes. We did not measure DRAM traffic.

| Model | Original NVFP4 ms | Paired QK ms | Paired + packed ms | Matched MXFP8 ms | F+B ratio | Step ratio | NVFP4 targets/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| E64 | 54.66 | 48.87 | 47.94 | 60.39 | 1.302× | 1.260× | 683,591 |
| E128 | 41.93 | 37.76 | 37.02 | 43.84 | 1.238× | 1.184× | 885,052 |

The two changes together improved NVFP4 throughput over the previous panel runs by 14.0% and 13.3%. The MXFP8 arm already benefits from paired QK. Packing alone reproduced all 524 triples of loss, accuracy and gradient norm and all five validation checks in each precision on both GPUs. This exact comparison is against the paired deterministic control. Relative to the original compiled QK path, the final NVFP4 validation loss changed by +0.00054 on E64 and −0.00196 on E128. At matched data NVFP4 still trails MXFP8 by 0.01627 and 0.02060 loss respectively.

The [isolated comparison](preparation.csv) used ABBA BAAB and its reversal in four groups, with four-second gaps and 32 graph replays per sample. A runs inverse rotation and normalization into BF16, then packs both gradient orientations. B fuses those steps. Both include column preparation and stochastic scale rounding with the same draws. All returned buffers matched bitwise. Preparation fell from 702 to 451 µs on E64 and 521 to 334 µs on E128 per block. Four times those differences gives 1.01 and 0.75 ms, close to the 0.93 and 0.73 ms reductions measured in the full backward.

## Remaining time

[CUDA Graph kernel trace](kernels.csv) covers 12 measured steps per arm after warmup. Both profiles reproduced the first 24 training readings per precision. The table sums per-name median times for the NVFP4 arm. Routing includes names containing `routing_` and excludes the router projection. The expert reduction counts only TokenReduce kernels. The packing row counts the two orientation-producing kernels and excludes later scale rounding. Overlapping kernels mean these costs need not add to total step time.

| GPU time per update | E64 | E128 |
|---|---:|---:|
| Routing | 4.49 ms | 5.43 ms |
| BF16 flash attention | 4.38 ms | 3.32 ms |
| Expert token reduction | 2.28 ms | 0.83 ms |
| QK and V gradient packing | 1.40 ms | 1.06 ms |
| Unaligned tied head weight gradient | 1.29 ms | 1.32 ms |
| Clipping and optimizer, separate phase measurement | 6.83 ms | 7.66 ms |
| Further saving needed at fixed MXFP8 median | 1.48 ms | 3.30 ms |

Shared speedups have limited impact on the ratio. Removing a millisecond from both arms closes only 0.23 ms of the required gap. Investigate aligned head gradients for absolute throughput and residual prenorm with projection packing for the remaining precision-specific cost. Preserve the 257-class objective and compare both arms on the same optimization.

## Reproduce

From the checkout, set CUDA_VISIBLE_DEVICES to 1 for E64 or 0 for E128 and CUBLAS_WORKSPACE_CONFIG to `:4096:8`. The archived comparison checks the GPU UUID. Set OMP_NUM_THREADS and TORCHINDUCTOR_COMPILE_THREADS to 4. Use fresh output paths. The study requires the local TinyStories byte-token array.

```bash
python -m benchmarks.compare_situ_h128_attention 64 det hat64det.json
python -m benchmarks.compare_situ_h128_attention 64 sdpa hat64sdpa.json
python -m benchmarks.compare_situ_h128_attention 64 mx hat64mx.json
python -m benchmarks.compare_situ_h128_attention 64 packed hat64packed.json
python -m benchmarks.probe_situ_h128_rotary 1024 prep64.json
python -m benchmarks.report_situ_h128_attention
```

For E128 substitute 128 for the expert count and 768 for the width. The report reads this archive. The tuner winner files under each mx output's adjacent .plans directory are archived as plan64.json and plan128.json. The study changes no public layer defaults.

To regenerate the traces, use Nsight Systems with CUDA Graph node tracing, CUDA and NVTX tracing, and cudaProfilerApi capture on `python -m benchmarks.profile_situ_published_model hat64packed.json` and the corresponding E128 file. Export to SQLite. Run `python -m benchmarks.report_situ_model_trace kernels.csv trhat64packed.sqlite trhat128packed.sqlite --split-gemm`.
