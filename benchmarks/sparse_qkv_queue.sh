#!/usr/bin/env bash
# Run one worker per visible 5090. Each matched A/D pair stays on one card.
set -euo pipefail
: "${OUT:?}" "${PY:?}" "${CORPUS:?}" "${CUDA_VISIBLE_DEVICES:?}"
case "$CUDA_VISIBLE_DEVICES" in
  0) queue=(841A 841D 841B 841C 843D 843A) ;;
  1) queue=(842C 842B 842D 842A 843B 843C) ;;
  *) exit 2 ;;
esac
trap 'echo "$?" > "$OUT/train-$CUDA_VISIBLE_DEVICES.exit"' EXIT
for item in "${queue[@]}"; do
    seed=${item:0:3}
    arm=${item:3}
    run="$OUT/$seed/$arm"
    mkdir -p "$run"
    opts=()
    case "$arm" in
        B) opts=(--warp-norm) ;;
        C) opts=(--qkv vector) ;;
        D) opts=(--qkv vector --warp-norm) ;;
    esac
    echo "$(date -Is) start $item"
    nvidia-smi --query-gpu=index,uuid,power.draw,clocks.sm,temperature.gpu,memory.used --format=csv > "$run/gpus.csv"
    "$PY" -m benchmarks.train_sparse_mlm "$run" swiglu --corpus "$CORPUS" \
        --attention mxfp8 --execution compact --outer-scales hybrid \
        --steps 12000 --seed "$seed" --log-every 50 --eval-every 500 \
        --save-every 3000 --keep-eval-checkpoints --val-batches 32 "${opts[@]}" \
        > "$run/train.log" 2>&1
    echo "$(date -Is) complete $item"
done
