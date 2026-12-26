# Dense update speed after batching Muon and retuning

[Parallel SiTU backward](overlap/README.md) cleared 1.25× in every group at D512. Muon reached 1.257× MXFP8 and AdamW 1.359× over three seeds. The [two-term reciprocal](inverse/README.md) saved 14 µs in the trace and had mixed effects on wall time. Qualification uses the original zero-aware arithmetic.

[Four-word Philox with split-K](packets/README.md) won 16 of 16 timing groups on seed 741, reaching 1.235–1.236× with Muon. Both changes affect training histories. Keep this combination experimental.

[Zero-aware gradient packing](zero_guard/README.md) improved D512 full updates by 0.56–0.73% over paired stores on seed 741. AdamW reached 1.319–1.320× and Muon 1.228–1.232× MXFP8.

[Paired gate stores](situ_panels/README.md) improved 23 of 24 complete-update groups at 8K with matched histories. Both widths selected them in 32-trial searches. [D1024 Muon](confirm1024/README.md) subsequently passed the revised 1.25× target on three seeds. The later parallel run qualifies D512 Muon.

[Packing X, gate/up and down on one grid](pack_grid/README.md) sustained 1.30322× on D512 AdamW at 8K. The weakest of 12 groups reached 1.30047×.

[Generating scale samples inside backward](rounding/README.md) preserved all 524 steps of seed 741. D512 AdamW reached 1.29983× and 1.30028× in two comparisons with four of eight groups at or above 1.30×. D512 and D1024 Muon reached 1.216× and 1.268×. On E32 the combined change lost the first group for both optimizers.

**Batching independent Muon solves across layers increased complete NVFP4 throughput by 18.8% at D512 and 4.4% at D1024.** Both precision arms reproduced all 524 updates of the original seed-741 histories at both widths. This is an execution change. The optimizer, data, clipping, weight decay and five Newton–Schulz steps stay fixed.

[Dense SiTU cache hints](evict/README.md) improved full training throughput by 0.69–0.86% across three seed-741 comparisons with identical 524-step histories. Both widths selected the hint in 32-trial searches.

## Which schedules to keep

| Model and optimizer | MXFP8 ms | NVFP4 ms | NVFP4 / MXFP8 throughput | Loss MX → NV | Accuracy MX → NV |
|---|---:|---:|---:|---:|---:|
| [D512 AdamW](d512/stackadamw.json), original | 6.471 | 5.091 | 1.271× | 0.7361 → 0.7674 | 78.34 → 77.11% |
| [D512 Muon](d512/stackmuon.json), serial | 9.449 | 8.119 | 1.164× | 0.6937 → 0.7248 | 79.49 → 78.80% |
| D512 Muon, batched | 8.152 | 6.835 | 1.193× | same | same |
| [D1024 Muon](d1024/stackmuon.json), serial | 33.192 | 27.076 | 1.226× | 0.5683 → 0.5954 | 82.89 → 82.01% |
| D1024 Muon, batched | 32.104 | 25.929 | 1.239× | same | same |
| D1024 Muon, batched and retuned | 32.097 | 25.806 | 1.244× | same | same |

Use the original D512 schedules and enable batching on Muon. Keep the [D1024 retuned plan](d1024/plans.json) as an opt-in candidate. At D1024 the incremental NVFP4 gain from retuning was 0.41–0.52% across four groups with identical loss, accuracy and gradient norm histories. D1024 AdamW already cleared the target in the [three-seed study](../README.md) and was outside this retest.

The 1.30× goal still needs roughly 0.11 ms on D512 AdamW, 0.56 ms on D512 Muon and 1.12 ms on D1024 Muon at these MXFP8 timings. The [phase and memory table](updates.csv) includes setup peaks and resident allocations added per arm. Allocator reuse makes them order dependent. Timing p50, p95 and p99 describe 16 window means. The phase events sample the last step in each window.

## What changed in the optimizer

The original dense optimizer issued separate solves in each block. The grouped implementation batches equal-shaped operands across blocks. QKV retains independent 64-row heads. Gate and up have independent H×D solves, and down keeps D×H. Each logical matrix still uses a learning rate of 0.0003 × 0.2 × sqrt(max(rows, columns)). Attention therefore uses D while the two MLP projections use H, which is 1,280 or 2,560. Keeping each original BF16 norm reduction shape avoids changes to the reduction tree. The CuTe momentum and publication kernels consume FP32 state and BF16 gradients.

[Isolated D512](mu512.json) took 3.675 ms serial, 2.587 ms batched and 2.363 ms with fused momentum and publication. [D1024](mu1024.json) took 14.103, 13.263 and 12.791 ms. The state checks covered three clip values. In model training the serial and grouped paths also matched validation, RNG, BF16 parameters, FP32 masters and optimizer states at updates 12, 140, 268, 396 and 524. Batching also improved MXFP8 throughput by 15.9% and 3.4%, so the format comparison gives both arms the change.

## What the larger search bought

[Both](d512/plans.json) [searches](d1024/plans.json) measured 32 schedules per precision per projection, plus the NVFP4 paired retention checks. SiTU used all three MXFP8 saved-gate tiles and 32 NVFP4 schedules with split-K available. The NVFP4 tuners preserved the training RNG and returned the same selection with zero additional trials on immediate cache lookup.

At D512 the O projection spent 3.50 µs more in forward and saved 3.65 µs in matched backward by preparing columns early. QKV deferred packing. The SiTU down weight gradient switched to four partial reductions. On the complete NVFP4 step the combined changes gave 1.000× with AdamW and 1.002× with Muon. The latter varied in direction. The Muon validation loss moved from 0.72482 to 0.73982 at update 524. The comparison changes several schedules and does not attribute the loss difference to a specific kernel. The three-seed results for the original schedules remain the learning reference.

At D1024 both projections saved columns in the selected plan. Compared with deferring that work at identical gradient settings, QKV paid 8.50 µs in forward and saved 18.31 µs in backward. O paid 6.14 µs and saved 8.23 µs. The older D1024 plan already saved both sets of columns. The small gain over that plan includes new dW and dX schedules.

## What still costs time at D512

[Nsight Systems](profile.csv) recorded steps 13–24 after reproducing the tuned AdamW runs. Each row divides overlapping time equally among active kernels. Gaps are intervals with no traced graph kernels between the first start and last finish. The name-based groups are approximate. Main products include named fused GEMM kernels. Other includes packing, clipping-related work before the first multi-tensor norm, metrics and unclassified kernels.

| Median ms | MXFP8 | NVFP4 |
|---|---:|---:|
| Main products | 2.737 | 1.114 |
| Torch attention forward | 0.324 | 0.330 |
| Torch attention backward | 0.914 | 0.948 |
| SiTU derivative | 0.345 | 0.329 |
| QK norm and RoPE | 0.197 | 0.206 |
| Other norm-related kernels | 0.354 | 0.356 |
| Optimizer | 0.590 | 0.582 |
| Other | 0.814 | 1.049 |
| Gaps | 0.166 | 0.183 |
| Whole graph | 6.441 | 5.100 |

The largest common cost is deterministic BF16 attention. The [same-layout attention test](attention.json) measured 54.8 → 46.8 µs forward and 159.8 → 176.3 µs backward when switching from Torch SDPA to autotuned RTX. Combined time rose from 214.6 to 223.1 µs, so keep SDPA. Both implementations were repeatable with relative L2 below 0.25% for O and all three gradients against FP32 math attention. The next NVFP4-specific target is the SiTU derivative and preparation work. Its benefit must survive the complete training step.

## Reproduce

Use the [parent environment and protocol](../protocol.md) with 16 × 512 positions, fixed masks, RMS prenorm, QK RMSNorm, FP32 RoPE, BF16 bidirectional attention and the original optimizer recipes. The comparison interleaves every pair in ABBABAAB, BAABABBA, BAABABBA and ABBABAAB order with four-second gaps. GPU 0 swaps the letters. Each letter advances 32 updates. All arms warm up for 12 updates. Each pair uses the reciprocal median of four within-group latency ratios. Validation is outside the timed intervals.

For a normal training run, add `--group-dense-muon` to the Muon command in the parent protocol. For these comparisons set `b` to a fresh directory and use the archived plans or regenerate them. Start the second stage after both searches finish.

```bash
mkdir -p "$b/d512" "$b/d1024"
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.tune_dense_refresh 512 "$b/d512"
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.tune_dense_refresh 1024 "$b/d1024"
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.compare_dense_refresh adamw "$b/d512/plans.json" "$b/d512/stackadamw.json"
for d in 512 1024; do
    CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.probe_situ_dense_muon "$b/mu$d.json" --width "$d" --expanded
    CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.compare_dense_refresh muon "$b/d$d/plans.json" "$b/d$d/stackmuon.json"
done
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.probe_dense_attention "$b"
CUDA_VISIBLE_DEVICES=0 nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite -o "$b/trace512" python -P -m benchmarks.trace_dense_refresh adamw "$b/d512"
python -P -m benchmarks.report_dense_refresh --root "$b" --trace "$b/trace512.sqlite"
python -P -m benchmarks.report_dense_refresh --root "$b"
```
