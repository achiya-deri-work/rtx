# Flat routing and E128 measurement protocol

Use the [E128 environment and training stream](../protocol.md) on the same two idle HOME RTX 5090s. Run each job in a fresh process from the repository root. The script checks the training data, initial weights, reference histories and physical device for each optimizer. The following commands reproduce the two GPU jobs and the offline audit.

```sh
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
for i in 0 1; do
  export CUDA_VISIBLE_DEVICES=$i
  opt=adamw
  rev=""
  if [ "$i" = 1 ]; then opt=muon; rev=--reverse; fi
  python -m benchmarks.live_fused_prices "$opt" "$out/liblive$i.json"
  python -m benchmarks.probe_fused_prices "$out/libprobe$i.json" $rev
done
python -m benchmarks.report_fused_prices "$out"
python -m pytest -q tests/test_routing_fused_prices.py tests/test_router_h128_columns.py tests/test_routing_byte_quantile.py tests/test_routing_warp_quantile.py
```

The [paired trainer](../../../../benchmarks/live_fused_prices.py) uses the same four-layer D768 causal decoder and seed 711 as the [prototype](../README.md). Both arms select the library backend explicitly with 256 producer threads. Other experimental graph rewrites, wide repair and matched optimizer schedules remain in place. The training metric history includes loss, accuracy and gradient norm. Each arm warms up for 100 updates then runs 16 windows of 100 updates, with one shared-precision MXFP8 validation pass over 524,288 targets and a flushed local log line per window. Data is GPU resident. Setup, checkpoint writes, the extra diagnostic evaluation and the pauses are outside all clocks.

GPU time includes all training graph replays, copies and internal gaps. The training timer extends through host metric readback. The wall timer extends through validation and the local print. Subtracting measured validation and training from wall time bounds printing, Python bookkeeping and timer costs together. We divide each window by 100 before reporting per-step overhead. The [earlier separate graph trace](../../published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/README.md) measures internal gaps directly on a previous version.

The [stage probe](../../../../benchmarks/probe_fused_prices.py) times five pricing rounds, initial top-k and load counting in compiled graph replay. A selects native_warp_wide with 128 row threads, including its ordinary fallback. B selects native_warp_fused with 256. Inputs change between groups. Exact integer assignments and expert loads are checked on normal, rounded, zero, scaled and softmax inputs. Each sample contains 16 replays. Sinkhorn, quota repair and the remainder of the model are outside this probe.

Both studies use ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four seconds between groups and labels reversed on GPU 1. Report the median of the four ratios of within-group median durations. Each arm supplies 16 timed samples. Percentiles in timing.csv are for 100-update windows in milliseconds. In prices.csv they are per replay in microseconds. In overhead.csv they describe window averages per step in microseconds. Recheck the archived JSON with `python -m benchmarks.report_fused_prices`.
