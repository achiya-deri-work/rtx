# E128 pricing protocol

Use two idle HOME RTX 5090s, Torch 2.15.0+cu132, CuTe DSL 4.9, the [original training environment](../published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/projection_rng/finish64/README.md) and the same local TinyStories stream. Run from the repository root. Data and device checks associate GPU 0 with AdamW and GPU 1 with Muon. Use a fresh Python process for each command so the benchmark-only routing patch starts with a cold routing plan cache.

```sh
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
for i in 0 1; do
  export CUDA_VISIBLE_DEVICES=$i
  opt=adamw
  first=mx
  second=nv
  rev=""
  if [ "$i" = 1 ]; then opt=muon; first=nv; second=mx; rev=--reverse; fi
  python -m benchmarks.probe_situ_refresh "$out/fresh$i.json" "$opt" "$first"
  python -m benchmarks.probe_situ_refresh "$out/freshcross$i.json" "$opt" "$second"
  python -m benchmarks.probe_situ_qb_columns "$out/qb$i.json" $rev
  python -m benchmarks.live_situ_qb_columns "$out/qblive$i.json" "$opt"
  python -m benchmarks.compare_situ_qb_columns "$out/qbsame$i.json" "$opt"
done
python -m benchmarks.report_situ_qb_columns "$out"
python -m pytest -q tests/test_routing_wide_short.py tests/test_packed_repair_stages.py::test_cuda_complete_warp_selection_domain
python -m pytest -q tests/test_situ_qb_columns.py tests/test_routing_byte_quantile.py tests/test_routing_warp_quantile.py
```

To recheck archived results and regenerate the CSV files, run the report without an argument. The two drivers use different timing boundaries.

* **Routing screen.** The [probe](../../../benchmarks/probe_situ_qb_columns.py) times the compiled price and initial assignment stage only. It checks integer token assignments and expert loads against the existing wide byte selector. Input values change every window. Each schedule has 20 measured windows of 12 replays, following five warmup windows. The control has label zero. Ratios divide median times. The warp counts describe the producer CTA. Every consumer CTA has 1,024 threads. The screen excludes Sinkhorn and quota repair.
* **Fixed NVFP4.** The [paired comparison](../../../benchmarks/compare_situ_qb_columns.py) holds all model and optimizer settings fixed. Twelve initial updates precede four interleaved groups of four 32-step windows per arm, with four-second gaps. The update clock measures every step. Phase events sample the last step of each window. Setup, validation and pauses are excluded. The paired speedup is the reciprocal of the median of four candidate/control ratios. The model compares optimizer and parameter state, RNG, complete metric histories and validation scores after warmup and after each group.
* **NVFP4 versus MXFP8.** The [live driver](../../../benchmarks/live_situ_qb_columns.py) gives both arms the new routing layout, matched shared reductions and, with Muon, the symmetric dense solver. Each arm has 100 warmups and 16 measured windows of 100 steps. Four groups follow ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second pauses. The Muon run swaps the precision labels. The prespecified ratio is the median of the four within-group ratios of median times. Per-window p50, p95 and p99 are in milliseconds for 100 steps. The wall clock adds common MXFP8 validation on 524,288 held-out targets after each window and flushed local logging. Diagnostic alternate validation, setup, checkpoint writes and pauses are outside the clock. Training data stays GPU-resident. No optimizer or precision changes are made during the comparison.
* **Refresh diagnostic.** The [separate experiment](refresh.md) uses the previous routing layout on both sides. It evaluates the same held-out tokens with two implementations at three steps. It does not change the timing or scoring of the main comparisons.
