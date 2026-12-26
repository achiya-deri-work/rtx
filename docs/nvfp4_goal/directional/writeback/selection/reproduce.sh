#!/usr/bin/env bash
# From the repository root on two idle HOME 5090s using the audited environment.
set -euo pipefail
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PATH MAX_JOBS=2
out=$(mktemp -d)
export TORCH_EXTENSIONS_DIR="$out/extensions"
echo "$out"
run_prepared_trials() {
    export CUDA_VISIBLE_DEVICES=$1
    export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
    python -P -m benchmarks.tune_situ_prepared "$2" "$out"
    python -P -m benchmarks.tune_situ_prepared "$2" "$out" --replay 722
    export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
    shift 2
    python -P -m benchmarks.tune_situ_prepared_layer "$out" "$@"
    python -P -m benchmarks.tune_situ_prepared_layer "$out" "$@" --reload
    python -P -m benchmarks.bind_situ_prepared "$out" "$@"
}
run_prepared_trials 0 adamw &
pid0=$!
run_prepared_trials 1 muon --reverse &
pid1=$!
wait "$pid0"
wait "$pid1"
CUDA_VISIBLE_DEVICES='' python -P -m benchmarks.report_situ_prepared "$out" --verify-data
