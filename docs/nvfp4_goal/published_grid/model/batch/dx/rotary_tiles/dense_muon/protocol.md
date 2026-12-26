# Dense Muon grouping on E128

Use the [32K and 64K controls](../protocol.md) with the BF16 router projection and two or four QK tiles respectively. Keep the four-block decoder, D768 H128 top-four, token order, clipping, optimizer arithmetic and compile settings fixed. Grouping is opt-in for these benchmark scripts. Use Torch 2.15 with CUDA 13.2, CuTe DSL 4.9 and the two HOME RTX 5090s.

First compare the existing independent Torch loop, grouped BF16 solves with Torch elementwise operations, and grouped solves with CuTe Nesterov lookahead and final decay and writeback. Compare model, FP32 momentum and master tensors elementwise after three graph replays with distinct clipping coefficients. This screen measures only the dense part of Muon after clipping. Each timing includes 12 replays, alternating order over ten rounds with two warmups. D1024 is a shape guard. End-to-end training here is D768 only.

Run the precision pair with grouped updates on both sides and verify each arm against its original record. Run a separate optimizer comparison with NVFP4 held fixed and the same published expert model on each side. Require exact weights, optimizer state, RNG and validation at updates 12, 140, 268, 396 and 524, plus every training triplet. Each complete training comparison uses ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps. Reverse labels on GPU 1. Each observation averages 32 updates. The 32K phase events measure the last update of each block. At 64K they come from a separate instrumented capture.

Use an empty output directory and run each device's commands separately. The D1024 screen retains one solve per tall 1024 × 512 projection after an earlier trial changed rounding. The original failed screen is kept as probe0.json for diagnosis.

```bash
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_VISIBLE_DEVICES=$gpu
ROOT=docs/nvfp4_goal/published_grid/model/batch/dx
if [ "$gpu" = 1 ]; then
    python -m benchmarks.probe_situ_dense_muon "$OUT/probe1.json" --width 768
    config=(--tokens 32768 --reverse --qk-tiles 2)
else
    python -m benchmarks.probe_situ_dense_muon "$OUT/probe0guard.json" --width 1024
    config=(--tokens 65536 --half-panel --tall --projections "$ROOT/banks/scale/profile" --qk-tiles 4)
fi
config+=(--wide-repair --share-dy --bf16-router --group-dense-muon)
python -m benchmarks.compare_situ_h128_scale "$OUT/update$gpu.json" "${config[@]}"
python -m benchmarks.compare_situ_h128_scale "$OUT/paired${gpu}serial.json" "${config[@]}" --dense-muon-control
nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
    -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$OUT/nodes$gpu" \
    python -m benchmarks.profile_situ_published_model "$OUT/update$gpu.json"
python -m benchmarks.report_situ_model_trace "$OUT/kernels$gpu.csv" "$OUT/nodes$gpu.sqlite" --split-gemm
```

After both devices complete, run `python -m benchmarks.report_situ_dense_muon "$OUT"`. Trace reports use 12 updates per precision after 12 warmups and check the first 24 observations per arm. Use the trace to attribute costs. Use the unprofiled timing runs to compare speed.

Run `python -m benchmarks.report_situ_dense_trace "$OUT"` against the two SQLite exports to generate families.csv. The grouping uses kernel names. It sums durations within each update before computing each median. The routing group covers explicitly named RTX routing kernels and omits unlabelled Inductor work. The expert Muon group includes normalization, Gram, polynomial, application and fused writeback. The lookahead group includes all dense and routed matrices.
