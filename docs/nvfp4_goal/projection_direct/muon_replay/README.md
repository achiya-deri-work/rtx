# Full Muon update replay on D512

[Replay harness](../../../../benchmarks/muon_projection_replay.py) · [Phase profiler](../../../../benchmarks/profile_projection_muon.py) · [GPU 0](mupr0det.json) · [GPU 1](mupr1det.json) · [Original learning comparison](../duration/README.md)

The same projection kernels that lose under ordinary compiled dispatch win under CUDA Graph replay. The larger gain comes from replaying the entire update for either precision. Switching only QKV and O to NVFP4 gives a smaller additional gain.

## What changes

The 18.23M decoder processes 4,096 targets per step. Both policies use NVFP4 SiTU, BF16 attention, RMSNorm, QK norm, and identical training data. MX uses MXFP8 for both directions of the two projections. NV uses direct packing from BF16 in each orientation, 4/6 forward scales, MS-EDEN and stochastic scale rounding for the gradient. It launches both gradient products concurrently. Refit + nearest also refits the forward scale and removes stochastic rounding of corrected gradient scales.

The model already uses fullgraph Inductor. Replay covers forward, backward, converting gradients for FP32 masters, clipping, Muon on separate Q/K/V and gate/up matrices, fused AdamW on remaining weights and the BF16 copy back. A fixed input buffer takes fresh tokens and two scalar clones preserve the loss and norm history. Eight ordinary updates warm the exact training stream. Update nine captures, then replays once. Evaluation reads the live model outside the graph. This experiment assumes a constant learning rate, stable tensor addresses and fixed shapes. It leaves the training API unchanged.

## Short interleaved test

Median milliseconds per complete update on each HOME RTX 5090. The relative columns compare NV to MX within each dispatch mode, in GPU 0 / GPU 1 order.

| Projections | Ordinary ms | Replay ms | Ordinary vs MX | Replay vs MX |
|---|---:|---:|---:|---:|
| MX | 12.541 / 12.908 | 8.620 / 8.332 | 1.000× | 1.000× |
| NV | 14.047 / 14.282 | 8.384 / 8.107 | 0.893 / 0.904× | 1.028 / 1.028× |
| Refit + nearest | 14.050 / 14.289 | 8.353 / 8.132 | 0.893 / 0.903× | 1.032 / 1.025× |

NV p95 / p99 were 14.504 / 14.591 ms and 14.970 / 14.996 ms under ordinary dispatch. Replay gave 8.391 / 8.393 ms and 8.123 / 8.133 ms. These tails are coarse. Each path has 16 samples of eight consecutive updates, alternating ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four seconds between groups. The cases rotate within groups, and GPU 1 reverses the initial order. Compiling, capturing, validation and instrumenting the phases are outside this timing.

### Where the difference comes from

Median milliseconds by phase. Host times include submission of work by Python, PyTorch and the compiled model. Device times use events in a separate capture. Host and device times overlap. The raw JSON field named `adamw` covers both optimizers.

| GPU | Projections | Ordinary host F / B | Replay GPU F / B | Replay optimizer |
|---|---|---:|---:|---:|
| 0 | MX | 2.272 / 5.236 | 0.983 / 2.753 | 4.658 |
| 0 | NV | 3.127 / 6.166 | 0.940 / 2.546 | 4.675 |
| 1 | MX | 2.300 / 5.040 | 0.954 / 2.666 | 4.502 |
| 1 | NV | 2.997 / 5.877 | 0.907 / 2.469 | 4.514 |

NV costs an extra 1.53–1.78 ms of host submission in forward and backward. Its replayed device work saves about 0.24–0.25 ms there, mostly in backward. The optimizer uses about 56% of total replay time with NV. Removing stochastic rounding and refitting saves 0.031 ms on one card and costs 0.025 ms on the other. The [longer learning study](../duration/README.md) also favors retaining stochastic rounding.

### Validation

An ordinary nondeterministic replay differed from the historical run at step 100. A separate nondeterministic test differed in the first parameter tensor by step ten. Those attempts supplied no accepted timings. Both paths here use deterministic algorithms with the extra uninitialized-memory fills disabled. These are fresh pairs, separate from the original convergence study. During the short checks, each pair matched BF16 model weights, FP32 masters, Muon momentum, AdamW counters and moments and CUDA RNG at updates 10, 13, 141 and 159. Loss and gradient norms matched exactly on updates 11–13. Final state hashes also matched across boards for each policy. Each phase used 16 observations after two warmups.

## Sustained Muon training

Each run has 3,000 updates, 12,288,000 training targets and 65,536 held-out targets per evaluation. The steady rate uses the harmonic mean of the 29 equal-token windows at steps 101–3,000, excluding evaluation and capture. The first NV run used replay first on GPU 0 and ordinary first on GPU 1. The MX runs reversed those orders. The two policy comparisons ran sequentially, so the interleaved comparison above is the stronger speed estimate.

| GPU / seed | Projections | Ordinary k/s | Replay k/s | Replay gain | Native loss | Accuracy | BF16 readout loss |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 / 711 | MX | [332.8](direct/mx/dense18/muon/mx-711.json) | [472.7](replay/mx/dense18/muon/mx-711.json) | 1.421× | 0.82507 | 74.796% | 0.82129 |
| 0 / 711 | NV | [295.2](direct/base/dense18/muon/fixed-711.json) | [487.2](replay/base/dense18/muon/fixed-711.json) | 1.650× | 0.83648 | 74.347% | 0.83189 |
| 1 / 712 | MX | [330.2](direct/mx/dense18/muon/mx-712.json) | [488.8](replay/mx/dense18/muon/mx-712.json) | 1.480× | 0.83703 | 74.446% | 0.83383 |
| 1 / 712 | NV | [296.1](direct/base/dense18/muon/fixed-712.json) | [503.0](replay/base/dense18/muon/fixed-712.json) | 1.699× | 0.84110 | 74.323% | 0.83774 |

NV gained 3.1% and 2.9% over MX with replay. For each policy and seed, all 31 recorded evaluation points, 30 training windows, clipping counts, gradient summaries, range diagnostics, final model and optimizer state hashes, and CUDA RNG hashes matched exactly between ordinary training and replay. Peak allocated memory over the full runs including warmup ranged from 0.817 to 0.858 GiB. Replay reuses graph-private allocations so the smaller steady allocator readings alone cannot establish a VRAM saving. The two seeds test replay equivalence. Use the separate four-seed study for the precision decision.

## Reproduction

Torch 2.15.0+cu132, CuTe DSL 4.9. Run each command on an idle board. The two boards use independent initialization seeds for the long comparison and identical seeds for the short checks. The training harness checks the recipe, model, initial readout, data and schedule against the matching historical record. It compares trajectories and state within each fresh deterministic pair.

```bash
out=$(mktemp -d)
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=4
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.profile_projection_muon "$out/mupr0det.json"
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.profile_projection_muon "$out/mupr1det.json" --reverse
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.muon_projection_replay "$out" base mx --seed 711
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.muon_projection_replay "$out" base mx --seed 712
python -m pytest -q tests/test_muon_projection_replay.py
```

To check the saved pairs without training, use `python -m benchmarks.muon_projection_replay docs/nvfp4_goal/projection_direct/muon_replay base mx --seed 711 --report` and repeat with 712.
