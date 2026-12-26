# Setup costs for tuned bidirectional encoders

[Cost by run length](budgets.csv) · [Measured timings and allocations](timings.csv) · [First update and capture](startup.csv) · [Three-seed paired training](../README.md)

**Training-loop speedups held in all six comparisons.** Including setup changes the decision for a 1,500-update job. With saved schedules, NVFP4 wins on D1024 and E128. D512 takes longer in NVFP4 with schedule reuse alone. The [compiled kernel follow-up](objects/README.md) brings it to 1.181× with AdamW and 1.146× with Muon plus AdamW when both formats reload executable objects. With fresh module searches, only E128 breaks even over this horizon.

| Model | Optimizer | Loop | 1,500 reused | 1,500 fresh | 15K reused¹ | 15K fresh¹ | Parity, reused¹ | Parity, fresh¹ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| D512 | AdamW | 1.361× | 0.861× | 0.350× | 1.231× | 0.765× | 3,323 | 36,450 |
| D512 | Muon + AdamW | 1.253× | 0.871× | 0.367× | 1.168× | 0.793× | 3,466 | 37,927 |
| D1024 | AdamW | 1.485× | 1.094× | 0.529× | 1.420× | 1.153× | 983 | 8,459 |
| D1024 | Muon + AdamW | 1.275× | 1.051× | 0.584× | 1.243× | 1.090× | 1,085 | 8,935 |
| E128 | AdamW | 1.386× | 1.184× | 1.059× | 1.357× | 1.321× | 443 | 992 |
| E128 | Muon + AdamW | 1.356× | 1.173× | 1.056× | 1.330× | 1.297× | 396 | 972 |

¹ Projections assume a constant post-warmup rate. Parity is the first estimated update count where NVFP4 repays its extra setup cost. The 1,500-update results use measured times. Ratios above one favor NVFP4. The table uses the existing grouped writer for E128 and skips its optional whole-update search.

The **E128 writer comparison** took 106.24 seconds on GPU 0 and 113.78 seconds on GPU 1. Both searches chose grouped publication. After skipping this comparison, both empty-cache runs still matched the original loss, accuracy and gradient norm at every update, and the final validation. At 1,500 updates the cost ratio including the writer comparison would have been 0.653× and 0.648×. Removing it brings the measured totals to 1.059× and 1.056×. The projected horizon for 1.25× with a fresh search falls from about 25,300 to 6,200 updates with AdamW and from about 32,400 to 7,600 with Muon.

Dense NVFP4 search took 67.8–70.2 seconds per model versus 13.0–13.4 seconds for MXFP8. At D512 with Muon the loop clears 1.25× by very little. Even with saved schedules, extrapolating a precise 1.25× crossover there is unreliable. A change of a few tenths of a percent in either steady rate could move it dramatically.

## What the clocks include

Each precision runs alone in a new Python process on the same physical RTX 5090 as its comparison. AdamW uses GPU 0. Muon with AdamW uses GPU 1. Each board runs both precisions with the order reversed across boards. This deployment check uses seed 742 and the original byte masks, initialization, precision recipes, RMS prenorm and QK normalization. Every loss, accuracy and gradient norm over all 1,500 updates must match its own archived reference exactly. The final 16-batch validation must also match. The larger E128 validation split is reserved for the separate learning study.

1. **Search** starts from empty RTX tuning directories. Compiler and driver caches stay in place. Dense MXFP8 screens three SiTU configurations and eight plans per projection. Dense NVFP4 uses the thorough 32-trial budget per role plus retention checks where enabled. E128 uses its [legal search portfolios](../../masked_e128/depth8/tuned/README.md) on each GPU. The budgets differ because this measures the cost of the actual search policies. Trials are never credited as training.
2. **Reuse** starts from data already on the device and the schedules saved by search. It times model construction, loading and applying the choices, optimizer construction, compilation, warmup and graph capture through update 12. The next 16 windows of 93 updates run back to back. Both clocks include optimizer work and training metric readback. There is no validation between windows. Imports, dataset preparation, extension loading, end validation, checkpointing and process teardown are outside the clocks.
3. **Search plus training** adds each precision's one-time search wall time to the separate reuse measurement. The E128 full-search row also charges NVFP4 for the optional two-writer comparison. Its setup includes two graphs, 268 updates per writer, nine state comparisons and timing gaps. Both writers produce the same state. The extra time applies only if the search returns the same writer used by the timed training run.

The 1,500-update costs sum measured phases. The other horizons and crossover counts are estimates. For a run of N updates we add startup to the cost of N − 12 further updates at the measured rate. A blank crossover means the sustained rate cannot maintain the requested ratio. Cost estimates assume unchanged workload, clocks, optimizer and cache validity. These single-process measurements complement the interleaved steady-state experiments. Use the paired results to judge small differences.

## Where startup time goes

| Model and optimizer | Precision | Startup (s) | First update (s) | First forward (s) | First backward (s) | Capture + first replay (s) |
|---|---|---:|---:|---:|---:|---:|
| D512 · AdamW | MXFP8 | 9.888 | 9.674 | 5.115 | 4.508 | 0.022 |
| D512 · AdamW | NVFP4 | 15.304 | 14.973 | 6.559 | 8.366 | 0.022 |
| D1024 · Muon | MXFP8 | 11.275 | 10.690 | 5.900 | 4.610 | 0.056 |
| D1024 · Muon | NVFP4 | 18.900 | 17.996 | 8.699 | 9.114 | 0.051 |
| E128 · AdamW | MXFP8 | 28.785 | 27.243 | 16.902 | 10.201 | 0.130 |
| E128 · AdamW | NVFP4 | 37.202 | 35.480 | 20.023 | 14.894 | 0.110 |

The first update accounts for roughly 95–98% of startup. A separate process synchronizes around each of the first 12 updates and checks the original history. CUDA events bracket the first forward, backward and optimizer phases. Their intervals include CPU dispatch and compilation waits on an empty stream. They are not kernel execution times. The ninth update captures the full training graph and replays it once. Compiler counters in the JSON include nested intervals and must not be summed.

### Does caching the compiled graph fix D512?

[Both graphs hit on all four reloads](compiler.csv). AOTAutograd bypassed its cache in every run. The first processes populated isolated compiler directories. All eight processes used saved RTX schedules and reproduced the same 1,500 loss, accuracy and gradient-norm triples and the final validation per precision. The table compares startup and measured total time including updates.

| Optimizer | MXFP8 startup, fill → reload | NVFP4 startup, fill → reload | MXFP8 total on reload | NVFP4 total on reload | Speedup on reload |
|---|---:|---:|---:|---:|---:|
| AdamW | 10.50 → 8.45 s | 16.12 → 13.56 s | 18.11 s | 20.66 s | 0.877× |
| Muon plus AdamW | 10.41 → 8.45 s | 16.14 → 13.63 s | 20.58 s | 23.29 s | 0.884× |

The first NVFP4 update still has substantial work after FX graph reuse. The counters establish which caches hit. They cannot apportion the remaining time between CuTe compilation, loading kernels, framework tracing and dispatch. The original qualification disables this graph cache to audit rewrite counts.

## Selecting a writer

For this E128 configuration, a short run can avoid the whole-update search. The opt-in helper below reuses a complete paired measurement for the same GPU, recipe and workload when one exists. On a miss it returns the first legal schedule, grouped publication with panel backward. It does not fabricate a measurement, append a trial or prevent a later search. An unsupported workload or a graph-capture call still raises. The strict lookup and measured tuning paths retain their previous behavior.

```python
from rtx.autotune.situ_prepared import PreparedWorkload, resolve_prepared_schedule

workload = PreparedWorkload(32768, 768, 128, "adamw", 8)
plan, measured = resolve_prepared_schedule(
    workload, recipe=recipe_id, output_dir=writer_journal
)
```

The recipe ID must identify the precision policy and bound kernel schedules. The study uses `benchmarks.train_tuned_e128.recipe`. Construct the writer specified by `plan.publication` before capturing the update. This experimental helper returns a choice and leaves optimizer ownership with the trainer. The benchmark uses a separate empty writer directory during deployment. It checks both that directory and the independently measured writer journal after training.

## Reproduce

Use the [training environment](../../masked_e128/depth8/protocol.md), the original GPUs and a new work directory. Run one shell per board with `i=0` or `i=1`. The numeric argument is model width. Width 768 selects E128. Use separate Python processes for the stages.

```bash
set -e
export CUDA_VISIBLE_DEVICES="$i" PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_HOME=/usr/local/cuda-13.2
export PATH="$CUDA_HOME/bin:$PATH" OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3 MAX_JOBS=2
for width in 768 512 1024; do
    folder="$work/$width-$i"
    first=nv
    second=mx
    if [ "$i" = 1 ]; then first=mx; second=nv; fi
    if [ "$width" = 768 ] || [ "$width" = 512 ]; then
        search="$first $second"
    else
        search="$second $first"
    fi
    for k in $search; do
        python -P -m benchmarks.commission_tuned_encoder "$i" "$width" "$folder" "$k"
    done
    if [ "$width" = 768 ]; then
        python -P -m benchmarks.commission_tuned_encoder "$i" "$width" "$folder" publication
    fi
    if [ "$width" = 512 ]; then
        run="$second $first"
    else
        run="$first $second"
    fi
    for k in $run; do
        python -P -m benchmarks.deploy_tuned_encoder "$i" "$width" "$folder" "$k"
    done
done
if [ "$i" = 0 ]; then widths="512 768"; order="mx nv"; else widths=1024; order="nv mx"; fi
for width in $widths; do
    for k in $order; do
        python -P -m benchmarks.profile_encoder_startup "$i" "$width" "$work/$width-$i" "$k"
    done
done
```

Collect both boards with `python -P -m benchmarks.report_encoder_deployment --inputs "$work" --folder "$work/report"`. Rebuild the archived results without a GPU using `python -P -m benchmarks.report_encoder_deployment` and run `python -P -m pytest -q tests/test_encoder_deployment.py tests/test_situ_prepared.py`.

### Repeating the local compiler cache check

Keep the completed D512 RTX journals from above. Use a new compiler directory for each board and precision. Both fill and reload run all 1,500 updates. Report the counter transitions separately from the RTX tuning cache.

```bash
folder="$work/512-$i"
for stage in fill reload; do
    order="mx nv"
    if [ "$i" = 1 ]; then order="nv mx"; fi
    if [ "$stage" = reload ]; then
        if [ "$i" = 1 ]; then order="mx nv"; else order="nv mx"; fi
    fi
    for k in $order; do
        TORCHINDUCTOR_CACHE_DIR="$folder/compiler-$k" \
            python -P -m benchmarks.reuse_dense_compiler "$i" "$folder" "$k" "$stage"
    done
done
```

After collecting the main deployment results, run `python -P -m benchmarks.report_dense_compiler --inputs "$work" --folder "$work/report"`. Run both reports without arguments to audit the archives offline.
