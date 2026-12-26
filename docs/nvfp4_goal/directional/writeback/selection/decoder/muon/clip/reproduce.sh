#!/usr/bin/env bash
# Run on the two idle HOME GPUs in the parent experiment's environment.
set -euo pipefail
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PATH MAX_JOBS=2
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
out=$(mktemp -d)
export TORCH_EXTENSIONS_DIR="$out/extensions"
echo "$out"
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.train_situ_bound_clip "$out" --tokens 4096 &
pid0=$!
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.train_situ_bound_clip "$out" --tokens 8192 &
pid1=$!
rc=0
wait "$pid0" || rc=$?
wait "$pid1" || rc=$?
if [ "$rc" -ne 0 ]; then exit "$rc"; fi
CUDA_VISIBLE_DEVICES='' python -P -m benchmarks.report_situ_bound_clip "$out" --verify-data
