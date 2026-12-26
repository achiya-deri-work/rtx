#!/usr/bin/env bash
# Run from the RTX root in the audited environment on the two idle HOME cards.
set -euo pipefail
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PATH MAX_JOBS=2
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
out=$(mktemp -d)
export TORCH_EXTENSIONS_DIR="$out/extensions"
echo "$out"
train_expert_muon() {
    export CUDA_VISIBLE_DEVICES=$1
    python -P -m benchmarks.train_situ_bound_muon "$out" --tokens "$2" --search
    python -P -m benchmarks.train_situ_bound_muon "$out" --tokens "$2"
}
train_expert_muon 0 4096 &
pid0=$!
train_expert_muon 1 8192 &
pid1=$!
rc=0
wait "$pid0" || rc=$?
wait "$pid1" || rc=$?
if [ "$rc" -ne 0 ]; then exit "$rc"; fi
CUDA_VISIBLE_DEVICES='' python -P -m benchmarks.report_situ_bound_muon "$out" --verify-data
