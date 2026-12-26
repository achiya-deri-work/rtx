# Reproducing H128 scratch measurements

Use the [E128 study environment](../banks/scale/profile/protocol.md) and the original TinyStories byte corpus. Each GPU runs its own measurement process. Both have SM120, Torch 2.15.0+cu132 and CuTe DSL 4.9. The experimental CuTe compiler uses TVM FFI and optimization level 3. Each 384-thread persistent CTA alternates two math groups on 128×64 outputs with K128 down and K256 dX in the selected schedule. B stays in expert-major 128-row panels with contiguous K and the original 128-row scale tiles.

The projection sweep uses eight measured rounds of twelve graph replays per configuration after two warmup rounds, reversing order each time. It checks the combined GEMM and reduction against the original path. The reported choice uses four values and 16 lanes, with a narrow down store and wide dX store. The faster 8-lane variants were within 0.5%. These synthetic screens use the designated GPU for each size. Use ratios within a size.

The isolated and complete comparisons use ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four seconds between groups and reversed labels on E64. Each of the 16 measurements per arm averages twelve graph replays for the expert bank or 32 updates for the decoder. The step ratio uses medians across the 16 measurements. The direction ratio uses the reciprocal median of the four NVFP4/MXFP8 group ratios. Initial warmup, validation and setup are outside the timed training blocks. The separate phase capture includes clipping and the optimizer. Setup peak allocation is process-local and can include compilation work.

Run each line from the repository root. Keep the earlier control files in place. The final report verifies the training data, initial weights, step and validation histories, timing order, and schedule settings.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
OUT=$(mktemp -d)
ROOT=docs/nvfp4_goal/published_grid/model/batch/dx
export CUDA_VISIBLE_DEVICES=0
python -m benchmarks.probe_situ_h128_half "$OUT/half.json"
python -m benchmarks.compare_situ_h128_scale "$OUT/final128.json" --tokens 65536 --tall --wide-repair --projections "$ROOT/banks/scale/profile" --half-panel
python -m benchmarks.tune_situ_h128_pool 128 "$OUT/cache128" --tall
python -m benchmarks.tune_situ_h128_pool 128 "$OUT/cache128" --tall --reload
nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
    -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$OUT/new64" \
    python -m benchmarks.profile_situ_published_model "$OUT/final128.json"
python -m benchmarks.report_situ_model_trace "$OUT/new64.csv" "$OUT/new64.sqlite" --split-gemm
export CUDA_VISIBLE_DEVICES=1
python -m benchmarks.probe_situ_h128_half "$OUT/half32.json" --tokens 32768
python -m benchmarks.compare_situ_h128_attention 64 packed "$OUT/final64.json" --align-head --dx-panel 128 --graph-cast --token-stripe --half-panel
python -m benchmarks.compare_situ_h128_half 64 "$OUT/bank64.json"
python -m benchmarks.compare_situ_h128_half 128 "$OUT/bank128.json"
python -m benchmarks.tune_situ_h128_pool 64 "$OUT/cache64"
python -m benchmarks.tune_situ_h128_pool 64 "$OUT/cache64" --reload
for e in 64 128
do
    cp "$OUT/cache$e/observations.jsonl" "$OUT/search$e.jsonl"
    cp "$OUT/cache$e/selected.json" "$OUT/selected$e.json"
done
CUDA_VISIBLE_DEVICES='' python -m benchmarks.report_situ_h128_half "$OUT"
python -m pytest -q tests/test_situ_half_panel.py tests/test_situ_published_grid.py
```
