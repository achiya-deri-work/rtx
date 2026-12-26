# Training the 331M encoder with measured schedules

The [original study](../README.md) used fixed schedules. The new experiment runs the same eight-block bidirectional model with the layer-local E128 router, tuned projections and tuned shared and routed SiTU. It selects the optimizer publication schedule using complete updates, then starts a new process for the paired training run.

**All 24 timing groups cleared 1.25×.** All six NVFP4 runs had lower held-out loss and error at matched training time. The three seeds repeat the original fixed-schedule experiments. They test the deployment of the tuned schedules and add no independent seeds to the original study.

| Optimizer | Median speed | Slowest group | NVFP4 steps at matched time | Equal-data Δ loss | Equal-data Δ error, pp | Equal-time Δ loss | Equal-time Δ error, pp |
|---|---:|---:|---:|---:|---:|---:|---:|
| AdamW | 1.376× | 1.372× | 2,050–2,055 | +0.00024 | −0.008 | −0.03196 | −0.978 |
| Muon plus AdamW | 1.357× | 1.352× | 2,025–2,028 | +0.00788 | +0.243 | −0.02479 | −0.759 |

Deltas are the mean of NVFP4 minus MXFP8 over seeds 741–743 on 630,784 held-out masked bytes. At 1,500 updates AdamW loss was higher on 741 and 742 and lower on 743. Muon loss was higher on all three. The actual NVFP4 continuations spent 99.90–99.95% of the MXFP8 training budget. See the [cross-model comparison](../../../tuned_encoders/README.md).

[Paired measurements](seeds.csv) · [Phase times and memory](updates.csv) · [Search results](trials.csv) · [O saves](output.csv)

## Complete updates for seed 742

| Optimizer and board | Precision | k tokens/s | Forward ms | Backward ms | Optimizer ms | Wall ms p50 / p95 / p99 | Resident MiB |
|---|---|---:|---:|---:|---:|---|---:|
| AdamW, GPU 0 | MXFP8 | 464.4 | 20.54 | 42.63 | 7.41 | 70.62 / 70.81 / 70.81 | 6,660 |
| AdamW, GPU 0 | NVFP4 | 639.1 | 15.38 | 28.68 | 7.24 | 51.30 / 51.44 / 51.47 | 5,219 |
| Muon plus AdamW, GPU 1 | MXFP8 | 447.4 | 19.72 | 41.49 | 11.99 | 73.25 / 73.30 / 73.31 | 5,287 |
| Muon plus AdamW, GPU 1 | NVFP4 | 606.3 | 14.65 | 27.51 | 11.81 | 54.02 / 54.25 / 54.65 | 3,820 |

Each row covers 16 windows of 93 updates after 12 warmup updates. Phase medians use the final replay in each window. Wall times use averages across each window including clipping and optimizer work. Setup, validation and checkpoint I/O are outside the training clock. The two boards have different clocks. Compare within each board. The slowest paired group reached 1.375× on GPU 0 and 1.355× on GPU 1.

## Validation for seed 742

| Optimizer | Wall speedup | MXFP8 loss | NVFP4 loss at 1,500 | Error change, pp | NVFP4 updates at matched time | NVFP4 loss at matched time | Error change, pp |
|---|---:|---:|---:|---:|---:|---:|---:|
| AdamW | 1.376× | 0.26058 | 0.26440 | +0.084 | 2,055 | 0.22989 | −0.934 |
| Muon plus AdamW | 1.357× | 0.24375 | 0.25328 | +0.321 | 2,026 | 0.22092 | −0.684 |

Both comparisons use 630,784 held-out masked bytes. Loss is in nats per target and the error change is NVFP4 minus MXFP8 in percentage points. Reading the 1,500-step NVFP4 weights with MXFP8 lowered the loss gap to +0.00272 and +0.00691 respectively. The remaining gap reflects differences learned during training.

The tuned and original runs matched every recorded training loss, accuracy and gradient norm over their common history. That includes all 1,500 MXFP8 updates and the first 2,049 AdamW and 2,025 Muon NVFP4 updates. The additional updates depend on elapsed time.

## What changed

Both models use 64 sequences of length 512, width 768, twelve 64-wide heads, a 512-wide shared expert, 128 routed experts of width 128 and top four. RMS prenorm, QK RMSNorm, FP32 rotary tables and bidirectional BF16 attention are fixed. Each layer does five per-sequence Sinkhorn iterations. Four quota pools of 16 samples each use one price update and exact repair. Router gain and offset remain trainable. The fixed E128 router checks that each expert receives exactly 256 slots per pool.

MXFP8 and NVFP4 both cover QKV, O, shared SiTU and routed SiTU in forward and backward. NVFP4 stores expert masters in FP32 and the optimizer publishes both packed orientations. The benchmark uses the experimental optimizer-owned weights and graph rewrites. Ordinary module state dictionaries cannot reconstruct the packed expert weights.

## Schedule selection

The [search](../../../../../benchmarks/tune_e128_stack.py) uses first-hit tuning with CUDA graphs, synthetic BF16 activations and the first block's initialized weights. Every candidate must preserve the outputs, input and parameter gradients and RNG advancement of its own precision under identical draws. Timing instability excludes a candidate from selection. The training comparison separately exercises fullgraph Inductor, real masked bytes and optimizer updates.

| Boundary | NVFP4 trials | MXFP8 trials | What varies |
|---|---:|---:|---|
| QKV forward with QK norm and RoPE | 12 | 6 | Panel rows and MMA tile or raster |
| QKV backward with inverse RoPE | 12 | 18 | dX and dW schedules and launch order |
| O | 32 plus joint checks | 5 forward and 18 backward | Tiles, raster, launch order and NVFP4 operand retention |
| Router, shared and routed SiTU | 12 | 9 | NVFP4 shared dW tiles and routed dY layout, MXFP8 shared and routed gate scheduling |

Both cards selected 8,192 rows per QKV panel. NVFP4 used K256 with a full N sweep on GPU 0 and K256 on GPU 1. MXFP8 used N4 on both. The tuned NVFP4 experts retained their original schedule. The two precisions have different legal portfolios and unequal trial counts. This compares the measured winners, without a claim of equal tuning cost. The first exploratory sweep included ten unsupported MXFP8 panel choices and six invalid NVFP4 dY tiles per card. The corrected search repeated those two roles and reused the other roles from their original compatible journals.

Both boards chose to prepare the O gradient operands in forward. The matched BF16-save control used the same dX, dW and launch order. The independent phase timings and the joint measurement must both favor the change.

| Card | Added forward, µs | Saved backward, µs | Joint BF16 saves, µs | Joint packed saves, µs |
|---|---:|---:|---:|---:|
| GPU 0 | 16.10 | 40.86 | 271.85 | 245.10 |
| GPU 1 | 12.25 | 39.32 | 257.74 | 228.69 |

## Publishing expert weights

The two alternatives publish the same sixteen gate/up and down weight banks. Each ran 268 updates with validation against the archived loss, accuracy and gradient norm. The two schedules matched byte for byte on parameters, optimizer state, layouts and CUDA RNG at all nine comparisons. Each stage used four paired groups with eight updates per timing window. The confirmation stage reversed the arm order.

| Optimizer | Search including setup and confirmation | Selected | Median gain on confirmation | Groups won |
|---|---:|---|---:|---:|
| AdamW | 104.5 s | Grouped | 0.52% | 4/4 |
| Muon plus AdamW | 112.1 s | Grouped | 0.12% | 4/4 |

The Muon gain is small enough to treat as a tie. Grouped publication is the incumbent. Changing it requires more than 0.2% median improvement and at least three group wins. Device, depth, optimizer and the bound NVFP4 search record are part of the publication cache key.

## Is O preparation worth doing in the model?

The control retains BF16 input and weight for O backward. It uses the fastest measured forward for that policy. The challenger saves packed columns for backward. Both run the same dX and dW schedules in the same order. A third option generates rounding values on demand for packed columns. This removes 100,671,488 bytes of explicit random tensors across eight blocks. That count measures rewritten tensor sizes, without estimating DRAM traffic.

Seed 741 uses the same tuned NVFP4 schedules as the longer seed 742 run. Each arm ran 12 warmup and 256 timed updates. Each pair followed four groups of the [balanced order](../protocol.md), using 16 updates per window. On GPU 0 the three AdamW states together exhausted VRAM during warmup. Two independent pairs each have their own BF16-save control. On GPU 1 all three Muon states fit together. Only GPU 1 directly compares both column variants.

| Optimizer | O column policy | Forward change ms | Backward change ms | Full update gain | Groups won |
|---|---|---:|---:|---:|---:|
| AdamW | Packed | +0.189 | −0.237 | 0.145% | 4/4 |
| AdamW | Packed and seeded | +0.183 | −0.304 | 0.238% | 4/4 |
| Muon plus AdamW | Packed | −0.028 | −0.198 | 0.386% | 4/4 |
| Muon plus AdamW | Packed and seeded | −0.005 | −0.238 | 0.429% | 4/4 |

Phase changes are differences of separate medians. Full update gains use paired wall timings including optimizer work. All variants reproduced the archived 268-step histories. Parameters, optimizer state, packed banks and CUDA RNG matched byte for byte at all five checkpoints in each comparison. Keep the measured column choice on this workload. The measured 0.048% gain from seeded rounding over ordinary columns on GPU 1 is too small to generalize.

## Reload and restart

Each run reloaded 32 NVFP4 and 40 MXFP8 bindings across eight layers with zero new trials. The publication schedule also reloaded without tuning. Both optimizers saved an NVFP4 checkpoint at update 105 and continued through update 198. A fresh process first forced all sixteen writers to recover from a scale overflow on update 13, then restored the checkpoint. Parameter, optimizer, layout and RNG digests and validation readings matched at both boundaries, including against the [earlier restart checks](../restart/README.md). No overflow recovery occurred on the measured training path.

## Reproduce

Use the [training environment and data](../protocol.md). Run GPU 0 for AdamW and GPU 1 for Muon. Use a separate fresh directory on each card. The checkpoint requires up to 4 GB per GPU. Run each command in its own process.

```bash
export CUDA_VISIBLE_DEVICES="$i" PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3 MAX_JOBS=2
python -P -m benchmarks.tune_e128_stack "$i" "$work"
python -P -m benchmarks.train_tuned_e128 "$i" "$work" publication
for seed in 742 741 743; do
    python -P -m benchmarks.compare_tuned_e128 "$i" "$work" "$seed" || exit 1
done
python -P -m benchmarks.train_tuned_e128 "$i" "$work" save
python -P -m benchmarks.train_tuned_e128 "$i" "$work" resume
if [ "$i" = 0 ]; then
    python -P -m benchmarks.compare_e128_prepared_output 0 "$work" --challenger columns
    python -P -m benchmarks.compare_e128_prepared_output 0 "$work" --challenger seeded
else
    python -P -m benchmarks.compare_e128_prepared_output 1 "$work"
fi
```

After both cards finish, run the two reports in order. Omit the arguments to rebuild the archived tables offline.

```bash
python -P -m benchmarks.report_tuned_e128 --inputs "$adamw" "$muon" --folder "$report" --corpus "$tokens"
python -P -m benchmarks.report_e128_prepared_output --inputs "$adamw" "$muon" --folder "$report"
```
