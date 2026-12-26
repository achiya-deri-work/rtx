#!/usr/bin/env bash
# Run from the repository root on two idle SM120 GPUs with the Torch 2.15 environment.
set -eu
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
export CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PATH MAX_JOBS=2
out=$(mktemp -d)
echo "$out"
export TORCH_EXTENSIONS_DIR="$out/extensions"
for gpu in 0 1; do
    export CUDA_VISIBLE_DEVICES="$gpu"
    rev=()
    size=()
    if ((gpu)); then
        rev=(--reverse)
        size=(--large)
        down=wide
        alt=short
    else
        down=short
        alt=wide
    fi
    python -P -m benchmarks.screen_situ_adjoint_short "$out/aderiv$gpu.json" "${rev[@]}" "${size[@]}" --keys {16,32}_{10011,10010,10111,11011,00011,00111,10001,10000}
    python -P -m benchmarks.screen_situ_adjoint_short "$out/agemm$gpu.json" "${rev[@]}" "${size[@]}" --keys 32_10011/{h128half,h128half2,h128half3,h256half,h256low,h128}/"$down"/{0,1} 32_10011/h128/{"$alt",free,half,halfwide,wide256}/1
    python -P -m benchmarks.screen_situ_adjoint_peaks "$out/amax2$gpu.json" "${rev[@]}" "${size[@]}"
    python -P -m benchmarks.profile_situ_adjoint_update "$out/apclip$gpu.json" "${rev[@]}"
    for name in fsmall flarge mlarge msmall tsmall tlarge; do
        opts=()
        if [[ $name == *large ]]; then opts+=(--large); fi
        if [[ $name == m* ]]; then opts+=(--mirror); fi
        if [[ $name == t* ]]; then opts+=(--trace); fi
        python -P -m benchmarks.compare_situ_adjoint_peaks "$out/${name}${gpu}.json" "${rev[@]}" "${opts[@]}"
    done
done
CUDA_VISIBLE_DEVICES='' python -P -m benchmarks.report_situ_adjoint_peaks --root "$out"
