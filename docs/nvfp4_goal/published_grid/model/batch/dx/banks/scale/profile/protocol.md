# Reproducing the E128 profile

Run from the repository root with the [parent study](../protocol.md) data and runtime. Use a fresh output directory. Model timings compare formats within a run. They use four interleaved groups with four seconds between groups. After warmup each observation covers 32 graph updates. The 32K comparison uses inline phase events and reversed order on GPU 1. The 64K comparison uses separate phase capture on GPU 0. Compare each optimization to the same GPU's original measurement. The timing difference between successive runs is an estimate and includes run-to-run variation.

Each command should run in a fresh process. The wide repair experiment temporarily replaces the private plan constructor during benchmark setup, so the graph cache must start empty. The original router and public projection defaults remain available.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
OUT=$(mktemp -d)
ROOT=docs/nvfp4_goal/published_grid/model/batch/dx/banks
SHORT="$ROOT/run0/precision.json"
LONG="$ROOT/scale/long.json"
export CUDA_VISIBLE_DEVICES=0
for tag in s32 s64
do
    source_run="$SHORT"
    if [ "$tag" = s64 ]
    then
        source_run="$LONG"
    fi
    nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
        -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$OUT/$tag" \
        python -m benchmarks.profile_situ_published_model "$source_run"
    python -m benchmarks.report_situ_model_trace "$OUT/$tag.csv" "$OUT/$tag.sqlite" --split-gemm
done
python -m benchmarks.probe_situ_h128_pack "$OUT/pack.json"
python -m benchmarks.probe_situ_h128_movement "$LONG" "$OUT/movement.json"
export CUDA_VISIBLE_DEVICES=1
python -m benchmarks.profile_situ_h128_batch "$SHORT" "$OUT/layers32.json" --scale
python -m benchmarks.profile_situ_h128_batch "$LONG" "$OUT/layers64.json" --scale
python -m benchmarks.probe_situ_h128_output "$LONG" "$OUT/output.json"
python -m benchmarks.probe_situ_h128_output "$LONG" "$OUT/qkv.json" --role qkv
python -m benchmarks.probe_situ_h128_repair "$OUT/repair.json"
python -m benchmarks.compare_situ_h128_scale "$OUT/fused32.json" --tokens 32768 --reverse --wide-repair
export CUDA_VISIBLE_DEVICES=0
python -m benchmarks.compare_situ_h128_scale "$OUT/winner.json" --tokens 65536 --tall --projections "$OUT"
python -m benchmarks.compare_situ_h128_scale "$OUT/fused.json" --tokens 65536 --tall --projections "$OUT" --wide-repair
CUDA_VISIBLE_DEVICES='' python -m benchmarks.report_situ_h128_profile "$OUT"
```
