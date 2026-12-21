#!/usr/bin/env bash
# Run from the repository root with the training autotune cache active.
set -euo pipefail
if [[ $# != 4 || -z "${CUDA_VISIBLE_DEVICES:-}" || "${CUDA_VISIBLE_DEVICES:-}" == *,* ]]; then
    echo 'Set CUDA_VISIBLE_DEVICES to one GPU and provide OUTPUT CORPUS S2_SWIGLU_DIR S4_SWIGLU_DIR' >&2
    exit 2
fi
root=$1
corpus=$2
python_bin=${PYTHON:-python}
all_metrics=$("$python_bin" -c 'from benchmarks.sparse_stack_report import METRICS; print(",".join(METRICS.values()))')
mkdir -p "$root"
for arm in s2 s4; do
    checkpoint=$3
    if [[ "$arm" == s4 ]]; then checkpoint=$4; fi
    dest="$root/$arm"
    mkdir "$dest"
    driver=("$python_bin" -m benchmarks.profile_sparse_sequence "$checkpoint" "$corpus" "$dest")
    nsys profile --sample=none --cpuctxsw=none --trace=cuda --cuda-graph-trace=node \
        --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite \
        -o "$dest/step" "${driver[@]}" trace
    for capture in node traffic occupancy; do
        case "$capture" in
            node) metrics=$all_metrics ;;
            traffic) metrics=dram__bytes_op_read.sum,dram__bytes_op_write.sum ;;
            occupancy) metrics=sm__warps_active.avg.pct_of_peak_sustained_active ;;
        esac
        ncu --profile-from-start off --replay-mode kernel --graph-profiling node \
            --clock-control none --cache-control none --metrics "$metrics" \
            -o "$dest/$capture" "${driver[@]}" counter
        ncu --import "$dest/$capture.ncu-rep" --page raw --print-units base --csv > "$dest/$capture.csv"
    done
done
"$python_bin" -m benchmarks.sparse_sequence_report "$root/report" "$root/s2" "$root/s4"
"$python_bin" -m benchmarks.sparse_sequence_view "$root/report"
