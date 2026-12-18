#!/usr/bin/env bash
# Run from the benchmark stack with torch, CUTLASS, ncu and nsys on PATH.
set -eu
src=$(realpath "${1:?RTX source directory}")
out=$(realpath -m "${2:?capture directory}")
driver=$(dirname "$(realpath "$0")")/profile_fa4_training.py
mkdir -p "$out"
metric_names=(
    gpu__time_duration.sum
    sm__cycles_elapsed.sum
    sm__ops_path_tensor_src_bf16_dst_fp32.sum
    sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed
    dram__bytes_op_read.sum
    dram__bytes_op_write.sum
    lts__t_bytes.sum
    dram__throughput.avg.pct_of_peak_sustained_elapsed
    lts__throughput.avg.pct_of_peak_sustained_elapsed
    lts__t_sector_hit_rate.pct
    sm__warps_active.avg.pct_of_peak_sustained_active
    smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct
    smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct
    smsp__warp_issue_stalled_barrier_per_warp_active.pct
    smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct
    smsp__warp_issue_stalled_wait_per_warp_active.pct
    smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct
    smsp__warp_issue_stalled_not_selected_per_warp_active.pct
    l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum
    l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum
)
metrics=$(IFS=,; echo "${metric_names[*]}")
shift 2
if (( $# == 0 )); then
    # Match the frozen release corpus even when supplemental suites are added.
    cases=$(PYTHONPATH="$(dirname "$driver"):${PYTHONPATH:-}" python -c 'from bench_rtx_fa4 import SMOKE_CASES, SUITES; print(" ".join([*SMOKE_CASES, *SUITES["packed16"]]))')
    read -ra workloads <<< "$cases"
else
    workloads=("$@")
fi
for case in "${workloads[@]}"; do
    data="$out/$case"
    mkdir -p "$data"
    echo "Tracing $case"
    if [[ ! -s "$data/trace.nsys-rep" ]]; then
        nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node \
            --capture-range=cudaProfilerApi --capture-range-end=stop -o "$data/trace" \
            python "$driver" "$case" --rtx-source "$src" --metadata "$data/timeline.json" >"$data/nsys.log" 2>&1
    fi
    if [[ ! -s "$data/trace.sqlite" ]]; then
        nsys export --type sqlite -o "$data/trace.sqlite" "$data/trace.nsys-rep" >>"$data/nsys.log" 2>&1
    fi
    echo "Collecting counters for $case"
    if [[ ! -s "$data/metrics.csv" ]]; then
        ncu --profile-from-start off --clock-control none --cache-control none \
            --metrics "$metrics" -o "$data/metrics" python "$driver" "$case" \
            --rtx-source "$src" --replays 1 --metadata "$data/compute.json" >"$data/ncu.log" 2>&1
        ncu -i "$data/metrics.ncu-rep" --csv --page raw --print-units base >"$data/metrics.csv.tmp"
        mv "$data/metrics.csv.tmp" "$data/metrics.csv"
    fi
done
