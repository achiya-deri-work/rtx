# Reproduce the QKV and O split

Run from the checkout root with Torch 2.15.0+cu132 and CuTe DSL 4.9. The archived results require the original training driver and typed plans, including the projection and expert schedules. The host token file remains local.

## Rebuild from raw data

```bash
set -e
export PYTHONPATH=$PWD
base=$PWD/docs/nvfp4_goal
testdir=$(mktemp -d)
mkdir "$testdir/e36_split"
for key in e36 e36_cross; do
    ln -s "$base/$key" "$testdir/$key"
done
cp -r "$base/e36_split/"{muon,adamw,muon_step.json,adamw_step.json} "$testdir/e36_split/"
python -m benchmarks.report_eden_bank_split "$testdir" "$testdir/e36_split"
python -m benchmarks.report_eden_bank_step "$testdir/e36_split"
for f in summary.csv trajectory.csv seeds.csv means.csv effects.csv index.html step.csv; do
    cmp "$testdir/e36_split/$f" "$base/e36_split/$f"
done
```

## Run fresh

Use idle local SM120 devices in the same physical order. The scratch tree restores the archived training source without touching the working tree. Run from bash.

```bash
set -e
data=$PWD/training_data/tinystories-train-00000.byte_tokens.npy
base=$PWD/docs/nvfp4_goal
out=$(mktemp -d)
mkdir -p "$out/src/docs/nvfp4_goal" "$out/e36_split"
cp -r benchmarks rtx "$out/src/"
cp -r "$base/constant_banks" "$out/src/docs/nvfp4_goal/"
for key in e36 e36_cross; do
    ln -s "$base/$key" "$out/$key"
done
(
    cd "$out/src"
    export PYTHONPATH=$PWD OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=4
    git apply --no-index "$base/e36/training.patch"
    run_card() {
        export CUDA_VISIBLE_DEVICES=$1
        python -m benchmarks.eden_bank_split "$base" "$out/e36_split" "$2" --tokens "$data"
        CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m benchmarks.profile_eden_bank_step \
            "$base" "$out/e36_split/${2}_step.json" "$2" --tokens "$data" "${@:3}"
    }
    run_card 0 muon &
    pid=$!
    run_card 1 adamw --reverse
    wait "$pid"
)
export PYTHONPATH=$PWD
python -m benchmarks.report_eden_bank_split "$out" "$out/e36_split"
python -m benchmarks.report_eden_bank_step "$out/e36_split"
CUDA_VISIBLE_DEVICES=1 python -m pytest -q -rs tests/test_eden_banks_cross.py tests/test_eden_banks.py tests/test_eden_factorial.py tests/test_eden_matrix.py tests/test_eden_duration.py tests/test_nvfp4_goal.py tests/test_eden_sparse.py tests/test_eden_projection.py tests/test_eden_bank_split.py
```

The learning study uses ordinary compiled training. Changes to stochastic draw consumption and subsequent routing are part of the precision intervention. The separate full-step check uses deterministic algorithms and disables filling uninitialized allocations. The schedule comparison keeps the same arithmetic on both sides. Each arm has its own FP32 master weights, moments, BF16 model and CUDA random state. The initial step includes compilation and is excluded from the measurements. The first eight steps warm all four arms. The last twelve give a separate CUDA-event breakdown.

The wall-clock samples synchronize before and after eight updates. Each A slot runs the three controls in rotating order, and B runs the tuned arm. Restricting the sequence to a single control and the tuned arm gives ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four seconds between groups. For each group divide the median tuned time by the median control time, then invert the median across the four groups. The p50, p95 and p99 describe the 16 eight-update averages per arm. Tail estimates are descriptive. Never combine phase medians from the separate trace to reconstruct a wall time.

## First-hit selection and isolated peak check

Use a fresh directory per board and code version. The [prior order](prior.patch) restores the earlier opening in a scratch copy only. All storage, numerical policy and legal candidates are unchanged. Cache hits retain previously measured winners. The two setup orders are QKV then O on GPU 0 and O then QKV on GPU 1. Reload reverses this for each board.

```bash
set -e
root=$PWD
out=$(mktemp -d)
mkdir "$out/prior"
cp -r benchmarks rtx "$out/prior/"
(cd "$out/prior" && git apply --no-index "$root/docs/nvfp4_goal/e36_split/prior.patch")
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=4
measure_projections() {
    local variant=$1 gpu=$2
    shift 2
    export PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=$gpu
    local name="$out/$variant$gpu"
    python -m benchmarks.tune_eden_bank_projections "$name.json" "${name}_cache" "$@"
    python -m benchmarks.tune_eden_bank_projections "${name}_reload.json" "${name}_cache" "$@" --reload
}
for gpu in 0 1; do
    flags=()
    if [ "$gpu" = 1 ]; then flags+=(--reverse); fi
    (cd "$out/prior" && measure_projections stune "$gpu" "${flags[@]}")
    CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=$PWD python -m benchmarks.probe_eden_projection_pair \
        "$out/pairq$gpu.json" "$out/pairq${gpu}_cache" "${flags[@]}"
    measure_projections sfinal "$gpu" "${flags[@]}"
done
```

The isolated pair compares the two full-grid candidates regardless of which wins a new search. In the original experiment the probe used a local override of the proposal order before the change was moved to the adapter. The resulting set and ordering are the same. All selection trials time joint forward and backward in eager CUDA Graphs. Deployment measurements compile fullgraph before capture. Re-run the four-schedule MXFP8 and NVFP4 comparison using the [matched study](../e36_cross/reproduce.md) to compare formats at equal search effort.
