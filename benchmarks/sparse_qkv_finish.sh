#!/usr/bin/env bash
# Run once from the frozen training snapshot alongside the two queues.
set -euo pipefail
: "${OUT:?}" "${PY:?}" "${CORPUS:?}"
trap 'echo "$?" > "$OUT/evaluation.exit"' EXIT
for i in 0 1; do
    while [[ ! -s $OUT/train-$i.exit ]]; do sleep 15; done
    if [[ $(cat "$OUT/train-$i.exit") != 0 ]]; then
        echo "Training queue $i failed"
        exit 1
    fi
done
pids=()
for i in 0 1; do
    CUDA_VISIBLE_DEVICES=$i "$PY" -m benchmarks.sparse_qkv_long "$OUT" \
        --device "$i" --corpus "$CORPUS" > "$OUT/eval-$i.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if [[ $status != 0 ]]; then exit 1; fi
"$PY" -m benchmarks.sparse_qkv_long "$OUT"
