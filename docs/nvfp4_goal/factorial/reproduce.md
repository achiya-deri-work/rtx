# Reproduce the projection and SiTU comparison

Run from the experimental checkout with the HOME training environment. The crossed runs use the same code as the [3,000-step controls](../duration/README.md). The report can audit the archived records in the current checkout. Use the restored source copy below for training and for step profiling. The original two cards ran the same assignments for both the original and the crossed arms.

```bash
root=$PWD
study="$root/docs/nvfp4_goal"
data="$root/training_data/tinystories-train-00000.byte_tokens.npy"
out=$(mktemp -d)
mkdir "$out/src"
cp -r benchmarks rtx "$out/src/"
cd "$out/src"
export PYTHONPATH=$PWD OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=4
git apply --no-index "$study/projection_stores/before_stores.patch"

cross() {
    CUDA_VISIBLE_DEVICES="$1" python -m benchmarks.eden_factorial \
        "$study/duration" "$out/results" "$2" "$3" --tokens "$data"
}

(cross 0 dense32 muon && cross 0 moe82 adamw) &
pid=$!
cross 1 dense32 adamw && cross 1 moe82 muon
wait "$pid"
python -m benchmarks.report_eden_factorial "$study/duration" "$out/results"
python -m benchmarks.plot_eden_factorial "$study/duration" "$out/results"
```

The 24 original and 24 crossed records use seeds 711, 712 and 713. The first launch of the two crossed workers stopped on an absent parent directory while writing the initial evaluation, before any optimizer step. The corrected worker creates the directory first. No partial trajectories were combined with the completed runs.

For timestamped telemetry, sample both local devices during the training interval.

```bash
nvidia-smi --query-gpu=timestamp,index,temperature.gpu,power.draw,clocks.sm,utilization.gpu,memory.used --format=csv,noheader,nounits -l 5
```

Rebuild the archived results without retraining from the repository root with its normal Python path.

```bash
study=docs/nvfp4_goal
python -m benchmarks.report_eden_factorial "$study/duration" "$study/factorial"
python -m benchmarks.plot_eden_factorial "$study/duration" "$study/factorial"
python -m pytest -q tests/test_eden_factorial.py tests/test_eden_matrix.py tests/test_eden_duration.py
```

## Dense dispatch

Use the restored source tree and environment from the first block. The unprofiled and instrumented commands run separately. Each trace excludes compilation, state comparisons and warmup. Leave out `--no-fill` to repeat the diagnostic with deterministic memory initialization enabled. Supply fresh output paths for each run.

```bash
cd "$out/src"
export PYTHONPATH=$PWD
for gpu in 0 1; do
    CUDA_VISIBLE_DEVICES=$gpu python -m benchmarks.profile_eden_factorial \
        "$out/dispatch$gpu.json" --controls "$study/duration" --tokens "$data" --no-fill
done
CUDA_VISIBLE_DEVICES=0 nsys profile -c cudaProfilerApi --capture-range-end=stop \
    --cuda-graph-trace=node -t cuda,nvtx --sample=none --cpuctxsw=none \
    --export=sqlite -o "$out/trace" python -m benchmarks.profile_eden_factorial \
    "$out/trace.json" --controls "$study/duration" --tokens "$data" --trace --no-fill
python -m benchmarks.report_eden_dispatch "$out/trace.sqlite" "$out/trace.json"
```
