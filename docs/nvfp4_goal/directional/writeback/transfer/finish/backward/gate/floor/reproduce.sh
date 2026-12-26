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
        stores=(current+base+{a,b,c}_{v,sv,pv,spv})
        shift=(v_1+{1,2,4})
    else
        stores=(current+{a,b,c}_{v,sv,pv,spv}+base)
        shift=(w_1+{1,2,4})
    fi
    python -P -m benchmarks.profile_situ_e32_floor "$out/focus$gpu.json" "${rev[@]}"
    python -P -m benchmarks.probe_situ_floor_dy "$out/slab2$gpu.json" "${rev[@]}"
    python -P -m benchmarks.screen_situ_floor "$out/slabfull$gpu.json" "${rev[@]}" "${size[@]}"
    python -P -m benchmarks.screen_situ_floor "$out/pstores$gpu.json" "${rev[@]}" --keys "${stores[@]}"
    python -P -m benchmarks.screen_situ_restore "$out/restore3$gpu.json" "${rev[@]}" "${size[@]}" --keys {n,w,v}_{0,1} n_1+{1,2,4} "${shift[@]}"
    for name in fsmall flarge mlarge msmall tsmall tlarge; do
        opts=()
        if [[ $name == *large ]]; then opts+=(--large); fi
        if [[ $name == m* ]]; then opts+=(--mirror); fi
        if [[ $name == t* ]]; then opts+=(--trace); fi
        python -P -m benchmarks.compare_situ_floor "$out/${name}${gpu}.json" "${rev[@]}" "${opts[@]}"
    done
done
CUDA_VISIBLE_DEVICES='' python -P -m benchmarks.report_situ_floor --root "$out"
