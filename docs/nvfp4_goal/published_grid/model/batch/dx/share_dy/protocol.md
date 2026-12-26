# Reproduce gradient sharing on E128

Use the [same environment, TinyStories data and measurement procedure](../half/protocol.md). Run from the repository root in fresh processes on the two HOME RTX 5090s. Each format sees the same 524 updates and five validation batches as its own original run. Keep the original [32K](../banks/scale/profile/fused32.json) and [64K](../half/final128.json) files in place.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
OUT=$(mktemp -d)
ROOT=docs/nvfp4_goal/published_grid/model/batch/dx
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_situ_h128_scale "$OUT/new32.json" --tokens 32768 --reverse --wide-repair --share-dy
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_situ_h128_scale "$OUT/new128.json" --tokens 65536 --tall --wide-repair --projections "$ROOT/banks/scale/profile" --half-panel --share-dy
python -m benchmarks.report_situ_share_dy "$OUT"
```

The 64K run uses a 64-channel expert scratch panel. The 32K run keeps the 128-channel panel. Each precision has 16 timed blocks of 32 updates, with 4 seconds between the four groups and reversed precision order at 32K. The step ratio divides the two median block times. Percentiles are across block averages. The 32K phase events come from the last update of each timed block. At 64K the phases come from a separate capture. Compare phases within a run.

The benchmark installs a post-gradient pass for these paired runs only. It bypasses consecutive BF16 to FP32 to BF16 conversions at four specific read-only arguments. It retains FP32 for the routed MXFP8 backward path. It requires static contiguous 2D input with zero storage offset and matching output shape and strides. The report checks the training and validation token hashes, initial weights, schedules, every recorded loss, accuracy and gradient norm, and every validation record. Equality applies within each precision.

For the follow-up trace, capture 12 updates in each precision and check the first 24 training records. The trace uses the same post-gradient pass. Use the separate interleaved measurements above for speedups.

```bash
export CUDA_VISIBLE_DEVICES=0
nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
    -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$OUT/cast64" \
    python -m benchmarks.profile_situ_published_model "$OUT/new128.json"
python -m benchmarks.report_situ_model_trace "$OUT/cast64.csv" "$OUT/cast64.sqlite" --split-gemm
```
