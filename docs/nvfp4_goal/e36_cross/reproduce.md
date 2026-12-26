# Reproducing E36 precision attribution

Use the checkout root, Torch 2.15.0+cu132 and CuTe DSL 4.9. The raw training records and probe CSVs are included. The dashboard is self-contained.

## Rebuild the reports on CPU

The training audit checks the archived driver fingerprints, initial weights, data, shape, optimizer, validation and tile coverage. The separate projection audit recomputes the winning plans and timing ratios.

```bash
export PYTHONPATH=$PWD OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=4
base=$PWD/docs/nvfp4_goal/e36
a=$PWD/docs/nvfp4_goal/e36_cross
out=$(mktemp -d)
cp -r "$a"/{adamw,muon,norms,xproj0.json,xproj1.json} "$out/"
python -m benchmarks.report_eden_banks_cross "$base" "$out"
python -m benchmarks.plot_eden_banks_cross "$base" "$out"
python -m benchmarks.report_eden_bank_norms "$base" "$out/norms"
python -m benchmarks.report_eden_bank_projections "$out"
for f in summary.csv seeds.csv means.csv effects.csv trajectory.csv norms/summary.csv projections.csv index.html; do
    cmp "$out/$f" "$a/$f"
done
```

## Fresh training and instrumentation

Use two idle SM120 GPUs. The scratch copy preserves the original E36 training source without modifying the checkout. The driver checks its source and the data against the archived controls before training. Each new model starts with cleared compiler guards. Use the same local byte-token file as in the [original study](../e36/reproduce.md).

```bash
set -e
root=$PWD
base=$root/docs/nvfp4_goal/e36
data=$root/training_data/tinystories-train-00000.byte_tokens.npy
work=$(mktemp -d)
cp -r benchmarks rtx "$work/"
mkdir -p "$work/docs/nvfp4_goal"
cp -r docs/nvfp4_goal/constant_banks "$work/docs/nvfp4_goal/"
(
    cd "$work"
    export PYTHONPATH=$PWD OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=4
    git apply --no-index "$base/training.patch"
    run_gpu() {
        export CUDA_VISIBLE_DEVICES=$1
        python -m benchmarks.eden_banks_cross "$base" "$work/cross" "$2" --tokens "$data"
        python -m benchmarks.profile_eden_bank_norms "$base" "$work/cross/norms" "$2" --tokens "$data"
    }
    run_gpu 0 muon &
    pid=$!
    run_gpu 1 adamw
    wait "$pid"
)
export PYTHONPATH=$PWD OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=4
python -m benchmarks.report_eden_banks_cross "$base" "$work/cross"
python -m benchmarks.plot_eden_banks_cross "$base" "$work/cross"
python -m benchmarks.report_eden_bank_norms "$base" "$work/cross/norms"
```

Seed pairing holds initialization and ordered data fixed. The GPU training path can vary between repeats. The extra norm runs cover seed 711 and two policies per optimizer. Their instrumentation changes timing. The saved files omit their throughput and allocation fields.

## Projection comparisons and GPU tests

Use the checkout directly. The benchmark refuses an existing output. The tests validate the committed study files and exercise the projection kernels.

```bash
export PYTHONPATH=$PWD OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_eden_bank_projections "$out/xproj0.json"
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_eden_bank_projections "$out/xproj1.json" --reverse
python -m benchmarks.report_eden_bank_projections "$out"
CUDA_VISIBLE_DEVICES=1 python -m pytest -q -rs tests/test_eden_banks_cross.py tests/test_eden_banks.py tests/test_eden_factorial.py tests/test_eden_matrix.py tests/test_eden_duration.py tests/test_nvfp4_goal.py tests/test_eden_sparse.py tests/test_eden_projection.py
```
