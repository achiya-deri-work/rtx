#!/usr/bin/env bash
# Run from the checkout. OUT must be an unused study directory.
set -euo pipefail
: "${CHECKPOINT:?sparse SwiGLU checkpoint required}"
: "${OUT:?new results directory required}" "${CUDA_VISIBLE_DEVICES:?one idle SM120 GPU required}"
if [[ ${ARM_D:-0} != 1 ]]; then
    : "${FIXTURE:?block4.pt required for the original shared expert study}"
fi
mkdir "$OUT"
export RTX_AUTOTUNE_CACHE_DIR="$OUT/autotune"
export CUTE_DSL_USE_EXTENSION_COMPILER=1 TORCHINDUCTOR_COMPILE_THREADS=1
PY=${PY:-python}
driver=("$PY" -m benchmarks.profile_sparse_stack --checkpoint "$CHECKPOINT")
if [[ ${ARM_D:-0} == 1 ]]; then
    driver+=(--arm-d)
fi
"${driver[@]}" --output "$OUT/timing.json"
nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
    -t cuda --sample=none --cpuctxsw=none --export=sqlite -o "$OUT/model" \
    "${driver[@]}" --timeline --output "$OUT/modelmem.json"

metrics=$("$PY" -c 'from benchmarks.sparse_stack_report import METRICS; print(",".join(METRICS.values()))')
capture_counters() {
    local name=$1 mode=$2 counters=$3
    shift 3
    ncu --profile-from-start off --replay-mode kernel --cache-control none --clock-control none \
        --graph-profiling "$mode" --metrics "$counters" -o "$OUT/$name" "$@"
    ncu -i "$OUT/$name.ncu-rep" --csv --page raw --print-units base > "$OUT/$name.csv"
}
driver+=(--reference "$OUT/timing.json")
capture_counters flatwhole graph "$metrics" "${driver[@]}" --output "$OUT/flatwhole.json"
capture_counters traffic node dram__bytes_op_read.sum,dram__bytes_op_write.sum \
    "${driver[@]}" --output "$OUT/traffic.json"
capture_counters nodes node "$metrics" "${driver[@]}" --output "$OUT/unrolled.json"
if [[ ${ARM_D:-0} != 1 ]]; then
    shared=("$PY" -m benchmarks.profile_sparse_shared "$FIXTURE")
    "${shared[@]}" "$OUT/shared_mem.json"
    for v in bf16 saved quick pair; do
        "${shared[@]}" "$OUT/shared_$v.json" --variant "$v"
    done
    capture_counters sharedcounts node "$metrics" "${shared[@]}" "$OUT/shared_ncu.json"
fi
"$PY" -m benchmarks.sparse_stack_report "$OUT" "$OUT/sparse_stack.json.gz"
"$PY" -m benchmarks.sparse_stack_view "$OUT/sparse_stack.json.gz"
