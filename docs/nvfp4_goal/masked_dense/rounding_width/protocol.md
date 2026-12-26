# D1024 SiTU gradient scale replication

## Training

This repeats the [D512 nearest-scale comparison](../directions/gradients/streams/README.md) at width 1,024. It uses the [96.8M bidirectional model](../protocol.md) with eight H2560 SiTU blocks and 16 heads of width 64. RMS prenorm, QK RMSNorm, FP32 rotary tables and BF16 attention are common. Keep the two optimizer recipes, initial weights, byte order, mask seeds and clip threshold fixed. The two models differ in depth and MLP width as well as attention head count. A difference between results cannot be attributed to width alone.

Each GPU trains three independent models per seed. AdamW runs on GPU 0 and Muon with AdamW on GPU 1. Seeds 741–743 each cover 1,500 updates of 16 × 512 positions with 1,232 targets per update. Both NVFP4 models use the same fresh RHT16 sign draws on every backward call. They keep 4/6 fitting, 1×16 forward scaling, the original payload quantization and stochastic rounding in both attention projections.

| Label | Projection and SiTU arithmetic | SiTU backward scale selection |
|---|---|---|
| mx | MXFP8 forward and backward | MXFP8 baseline |
| nn | NVFP4 forward and backward | Standard stochastic E4M3 |
| nearest | NVFP4 forward and backward | Constant threshold 0.5, ties toward the smaller scale |

The [training driver](../../../../benchmarks/masked_rounding_width.py) uses the [original D1024 schedules](../d1024/plans.json) to replay the complete convergence controls. It batches independent Muon solves in both precisions and uses paired eviction hints and inline rounding for both NVFP4 arms. The separate [524-step performance study](../refresh/rounding/README.md) used retuned schedules, including different SiTU gradient reductions. Its times are a separate comparison. No optimizer packs weights here.

Inductor must replace all eight SiTU random grids and 16 projection grids on the NVFP4 paths. The treatment changes both joined packs in every SiTU layer. The CUDA RNG position must match between the two NVFP4 arms at each group boundary. Each control must reproduce all 1,500 archived training triples of loss, accuracy and pre-clip gradient norm, every native validation and each archived common-precision validation. Check all models for finite optimizer state at completion.

## Scores and timing

Evaluate the same 19,712 targets at step 12 and every 93 updates thereafter. Late loss averages steps 1,221, 1,314, 1,407 and 1,500. The primary endpoint uses the same separate 157,696 masked targets as D512 at step 1,500. The common readout installs learned parameters in the MXFP8 graph, evaluates them and restores the baseline. Loss is mean cross-entropy in nats per masked byte. Accuracy columns are fractions.

The 12 warm updates count toward learning. Each pair then follows ABBABAAB, BAABABBA, BAABABBA and ABBABAAB or the complement, with four seconds between groups. Each letter advances a CUDA graph by 93 complete updates. Measure from input copy through metric readback including clipping and optimizer. Setup, validation and pauses are excluded. Phase times sample the final update of a window. Percentiles describe the 16 window means per variant and seed. Speed is the reciprocal median of the four paired test-to-control time ratios, using median times within groups. Report median speed over seeds and count passing groups across all seeds. The time comparison gives MXFP8 its first recorded validation at or beyond each NVFP4 training time, allowing up to 93 extra updates. See [curves](curves.csv) for the actual offsets.

Resident and peak MiB are incremental setup allocations with other graph owners potentially resident. Incremental training memory measures the largest allocation above a window's starting footprint. The measurements depend on setup order and allocator reuse.

## Matching an individual update

The [trace](../../../../benchmarks/trace_rounding_width.py) advances only the standard NVFP4 trajectory. At each of 25 steps from 1 through 1,500, run two additional single updates. The nearest-scale and MXFP8-backward copies start from identical parameters, FP32 masters, optimizer buffers, counters, CUDA RNG state, input and NVFP4 forward values. All models start from fresh state at step 1. Each subsequent comparison replaces the previous copy's state. Only the standard trajectory influences the next sampled state. The replay computes explicit FP32 threshold grids independently of the inline CuTe implementation. Both NVFP4 paths use the original paired schedule. The nearest path must reproduce the inline run’s first training triple. Following updates use the state from the standard path, so the nearest path’s own trajectory ceases to be a valid reference after step 1. The MXFP8 derivative uses a separate local forward to obtain its saved operands. It is a numerical reference with additional work.

Each trace records squared norms and absolute maxima of both vectors and their difference for every logical matrix, stage, block and pair. The eight blocks contain 16 Q, 16 K and 16 V matrices each, plus O, gate, up and down. The [original replay routine](../../../../benchmarks/masked_gradient_trace.py) checks the pre-clip norm and reconstructs the exact Muon master weights from the Nesterov input, five Newton–Schulz iterations, shape scaling and decay. The pre-update masters must be identical across all three arms and the control's training triples must match the entire archived history. The three pairwise records must agree for every shared tensor's norm and maximum.

The [trace table](trace.csv) uses shadow for MXFP8 backward at the NVFP4 forward point. The first window is step 1, early covers the eight sampled steps through 32, and late covers 11 steps from 384 through 1,500 for each of three seeds. The [cross-width table](widths.csv) uses the same 33 late observations per width with the median pooled across observations. This differs slightly from the median of per-step medians in the original D512 overview. The observations within one trajectory are correlated.

Within an observation, sum squared norms before dividing. Relative disagreement is ‖test − ref‖ / ‖ref‖. The share column averages each region's fraction of squared disagreement. To isolate directional change, compute the following for each individual logical matrix before pooling.

```text
directional energy = ‖test − ref‖² − (‖test‖ − ‖ref‖)²
                   = 2 ‖test‖ ‖ref‖ (1 − cos θ)
```

The direction fraction sums those energies and divides by the summed squared disagreement. It gives zero for a positive scalar rescaling, including when different heads change magnitude in opposite directions. The paired error ratio compares nearest to stochastic distance from the same shadow reference within each observation. No share of error measures a contribution to validation loss.

## Reproduce

Use the [HOME environment](../protocol.md), a fresh output directory and the local TinyStories training shard. Set GPU 0 for adamw and GPU 1 for muon and run these commands on each respective board. Keep the board idle apart from the study.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3 CUDA_HOME=/usr/local/cuda-13.2
python -P -m benchmarks.masked_rounding_width "$opt" "$out"
python -P -m benchmarks.trace_rounding_width "$opt" "$out"
```

After both boards finish, rebuild the tables. Omitting the root argument uses this directory. The tests use the archived records.

```bash
python -P -m benchmarks.report_rounding_width --root "$out"
python -P -m benchmarks.report_width_trace --root "$out"
python -P -m pytest -q tests/test_rounding_width.py
```
