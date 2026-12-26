# Short mixed prefill reproduction

Follow the [parent experiment](../README.md) through selection and fresh-process reload. Set `work` to the directory with the original trained snapshots and `short` to the directory containing the two updated journal trees from that experiment. Use the same GPU assignment. The commands below use independent copies and fail if the measurements add any trials.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
for i in 0 1; do
    export CUDA_VISIBLE_DEVICES="$i"
    opt=adamw
    if ((i)); then opt=muon; fi
    cp -r "$short/cache$i" "$out/cache$i"
    python -m benchmarks.prefill_short_mixed "$opt" "$work/$opt.pt" "$out/cache$i" "$out/run$i.json"
    python -m benchmarks.prefill_short_inputs "$opt" "$work/$opt.pt" "$out/cache$i" "$out"
done
python -m benchmarks.report_short_mixed "$out"
python -m benchmarks.report_short_inputs "$out"
```

For an offline audit, run the two report commands on this directory. The readers accept gzip-compressed JSON. In the raw timing records the existing timer always calls the control slot `nv`. The outer control name determines its actual format. All rotating-window records use full MXFP8 in that slot, with `full_nv` identifying the all-NVFP4 alternative. CSV speed divides control latency by candidate latency. Sample rows are in microseconds per graph replay. The fixed-window driver released the temporary BF16 model with `del bf` during measurement. The source now uses `bf = None` for lint compatibility. The archived script hash predates that edit.
