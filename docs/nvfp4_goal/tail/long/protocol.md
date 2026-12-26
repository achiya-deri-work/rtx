# Longer 16-block comparison

Use the existing [tail experiment](../protocol.md) with two new initializations and the same 16-block model. Use plain prenorm, Q/K RMSNorm before RoPE, ordinary BF16 residuals and final RMSNorm throughout. Keep the initial matrix sigma 0.02, reduced to 0.02 / √32 for O and down, with explicit two-sigma truncation. No post-branch normalization or LayerScale in these three arms. Compare ordinary NVFP4 with MXFP8 or BF16 forward on V, O and down in blocks 13–16 only. Backward retains the NVFP4 rule. As in the original screen, both upgraded arms reconstruct SiTU from saved BF16 preactivations before down. This affects rounding and cost.

Use 3,000 updates of 4,096 targets (12,288,000 training targets) and evaluate on the same disjoint 65,536 targets every 100 steps. Run seed 713 on HOME GPU 0 and 714 in reverse policy order on GPU 1. A fresh 10% learning-rate warmup now lasts 300 updates. This changes the early trajectory relative to the shorter screen. Do not pool the seeds from the two durations. Compare scores at corresponding update indices. Average steps 2,600 through 3,000 for the five-point late window. Also retain the earlier protocol's three-point summaries separately. The last five measurements share targets and initialization, so use seeds as the units of replication.

## Cost measurement

The [profiler](../../../../benchmarks/profile_tail_updates.py) replays the real trainer through update 400 with the correct ramp. Each arm has its own weights, FP32 masters, Muon momentum, AdamW state, live graph, gradients, data position and random stream. Warmup and graph construction finish before the timed calls. In each comparison, time updates 401–496 as 16 observations per arm, each averaging six consecutive updates. The timed CUDA stream includes token buffer copy from GPU-resident data, model forward, loss, accuracy, backward, clipping, optimizer updates, weight refresh and metric collection. There is no data loader, validation or checkpoint saving in these samples. This is the eager trainer captured in a CUDA Graph with fixed kernel plans. It is not a comparison of Inductor-compiled alternatives.

Each board runs ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps. Reverse labels and candidate order for GPU 1. Inspect concurrent processes and record device telemetry at group boundaries. Use median group ratios, retain the ratio of pooled medians as a cross-check and treat 2% as the screening threshold. Each arm completes four additional untimed updates to reach 500. Compare both native and common BF16 scores with the long-run references at steps 400 and 500. Check training loss, accuracy, gradient norms and clipping over all 100 updates. The control is restored from step 400 for the next pair. Require the same complete parameter and optimizer-state digest after both control replays.

The threshold table uses the first five-evaluation moving average at or below each target. Estimate training-only seconds from the corresponding step count times the paired baseline median, multiplied by the median cost ratio for the upgraded arm. No interpolation between validations. The 100-update cadence and variation in the data stream limit the timing resolution. These estimates exclude startup, validation and the different execution of warmup. They are not stopwatch measurements of a training job.

## Reproduction

Run in the same environment as the [earlier screen](../protocol.md) with the local byte file. The timing worker uses the GPU benchmarking skill's `paired_bench.py` helper. Pass its path with `--helper` if it is installed elsewhere. Reporting uses archived timing observations and requires no GPU or helper.

```bash
out=$(mktemp -d)
for g in 0 1; do
  (
    set -e
    export CUDA_VISIBLE_DEVICES=$g CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4
    seed=$((713+g))
    order=()
    if [ "$g" = 1 ]; then order=(--reverse); fi
    python -m benchmarks.train_nvfp4_tail --steps 3000 --depth 16 --seeds "$seed" --out "$out" --arms pre mx_vod4 bf16_vod4 "${order[@]}"
    python -m benchmarks.profile_tail_updates "$seed" --root "$out"
  ) &
done
wait
python -m benchmarks.report_tail_updates --root "$out"
```
