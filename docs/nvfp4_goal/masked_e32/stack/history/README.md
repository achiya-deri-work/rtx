# Per-sample Sinkhorn backward on E32

## Kernel selection

The [column kernel](../../../../../rtx/kernels/routing_sequence_grad.py) reads saved probabilities alongside the incoming derivative. Eight warps process eight adjacent experts. Each warp writes eight partial sums to shared memory. After a single barrier each warp finishes the same FP32 sum in registers, keeping the old 32-row reduction order. The original row kernel and forward pass remain unchanged.

The internal selector applies this schedule to 8,192, 16,384 and 32,768 tokens for 512-token sequences, E32, top four, five iterations and the 128-thread, four-expert backward plan. Other plans retain their existing kernels. QB and repair still operate on the pool.

| Tokens | GPU 0 original → selected, µs | GPU 1 original → selected, µs |
|---|---:|---:|
| 8,192 | 28.672 → 16.444 | 26.687 → 16.383 |
| 16,384 | 36.928 → 24.640 | 36.864 → 24.575 |
| 32,768 | 63.488 → 43.072 | 61.440 → 43.007 |

The [search](schedules.csv) covered 33 distinct alternatives varying the number of experts, the timing of the probability reads and the cross-warp reduction. Times cover all five row and column derivatives. Each median uses 24 randomized samples of 32 graph replays. Both boards ran the [bitwise column checks and compiled graph comparison with a double-precision reference](../../../../../tests/test_sequence_history.py). GPU 0 used Torch 2.15 and GPU 1 used Torch 2.14 for these tests. All timings used Torch 2.15.

## Complete updates at 8,192 tokens

The [paired measurements](updates.csv) use the same routing schedule on both sides of each precision comparison. Each seed-741 arm runs 12 warmup and 512 timed updates with the optimizer included. A group has four 32-update windows per arm. Pairwise order follows ABBABAAB or its reverse labeling, with a four-second pause between groups. The first trial used a directly selected candidate. The second reversed the order and exercised the package selector.

| Optimizer and order | MXFP8 ms | NVFP4 ms | MXFP8 gain | NVFP4 gain | NVFP4 vs MXFP8 |
|---|---:|---:|---:|---:|---:|
| AdamW [first](seqstep0.json) | 9.941 | 8.601 | 1.53% | 2.00% | 1.157× |
| AdamW [reversed](seqagain0.json) | 9.938 | 8.624 | 1.72% | 1.66% | 1.153× |
| Muon with AdamW [first](seqstep1.json) | 11.537 | 10.290 | 1.24% | 1.23% | 1.119× |
| Muon with AdamW [reversed](seqagain1.json) | 11.543 | 10.279 | 1.41% | 1.60% | 1.120× |

The new schedule won all 32 paired wall-time groups across both precisions, optimizers and orders. Within each precision, all 524 training readings reproduced the archive. The schedules matched validation, optimizer and RNG state at steps 12, 140, 268, 396 and 524. The whole-model comparison covers one seed at 8K only. The shared routing gain leaves about 0.96–0.98 ms with AdamW and 1.40–1.42 ms with Muon to reach 1.30× at the measured medians.

## Reproduce

Run from the repository root in the pinned environment with the package on PYTHONPATH. The original development comparison predates automatic selection. The current script uses the package for both orders.

```bash
out=$(mktemp -d)
for i in 0 1; do
    export CUDA_VISIBLE_DEVICES=$i
    python -P -m benchmarks.probe_sequence_history "$out/seqhist$i.json"
    python -P -m benchmarks.probe_sequence_history --replicate "$out/seqone$i.json"
    python -P -m benchmarks.compare_sequence_history "$i" "$out/seqstep$i.json"
    python -P -m benchmarks.compare_sequence_history --reverse "$i" "$out/seqagain$i.json"
done
python -P -m benchmarks.report_sequence_history "$out" --out "$out"
```
