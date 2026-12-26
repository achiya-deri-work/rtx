#!/usr/bin/env bash
# Run from the RTX root in the audited environment on the two idle HOME GPUs.
set -euo pipefail
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PATH MAX_JOBS=2
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
out=$(mktemp -d)
cache=${1:-"$out/cache"}
export TORCH_EXTENSIONS_DIR="$out/extensions"
echo "$out"
train_bound_layer() {
    export CUDA_VISIBLE_DEVICES=$1
    local tokens=$2
    shift 2
    if [ ! -f "$cache/e32_${tokens}_${CUDA_VISIBLE_DEVICES}/cold.json" ]; then
        python -P -m benchmarks.tune_situ_prepared_layer "$cache" "$@"
    fi
    python -P -m benchmarks.train_situ_bound "$cache" "$out/decoder" --tokens "$tokens" "$@"
}
train_bound_layer 0 4096 &
pid0=$!
train_bound_layer 1 8192 --reverse &
pid1=$!
rc=0
wait "$pid0" || rc=$?
wait "$pid1" || rc=$?
if [ "$rc" -ne 0 ]; then exit "$rc"; fi
CUDA_VISIBLE_DEVICES='' python -P -m benchmarks.report_situ_bound "$out/decoder" --verify-data --cache "$cache"
python -P -m benchmarks.plot_situ_bound "$out/decoder"
