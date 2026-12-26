# E36 with a fixed outer multiplier

[Protocol](protocol.md) · [Per-run training results](runs.csv) · [Curves](curves.csv) · [Seed differences](pairs.csv) · [Paired limits](summary.csv) · [Reproduction](reproduce.md)

**The registered E36 kernel clears both speed thresholds on both HOME RTX 5090s.** Fixing the routed weight multiplier changes mean loss by less than 0.0006 versus dynamic scaling in this 600-step test. The measured throughput difference between scale policies was about 0.2% for the whole model. The larger difference under Muon is shared by both NVFP4 recipes. Leave fixed scaling opt-in.

## Expert layer

36 experts, top six, 7,680 local tokens, 1,280 assignments per expert, D768 and H128. The compiled training graphs start with the same BF16 weights, input and supplied routing. They include weight preparation, SiTU, scatter, combine and all backward work including the route gradient. No optimizer or router computation is included here.

| Device | Reference | Forward | Backward | Combined | Worst forward group |
|---|---|---:|---:|---:|---:|
| [GPU 0](breg0.json) | Full MXFP8 | 1.389× | 1.671× | 1.579× | 1.386× |
| [GPU 1](breg1.json) | Full MXFP8 | 1.402× | 1.727× | 1.621× | 1.389× |
| GPU 0 | Previous fixed NVFP4 | 1.040× | 1.004× | 1.015× | 1.038× |
| GPU 1 | Previous fixed NVFP4 | 1.040× | 1.004× | 1.017× | 1.035× |

Reused the [screen protocol](../constant_banks/README.md) with the registered operator. Each ratio uses four groups, 16 samples of 12 forward and backward replays per implementation. All eight groups cleared 1.35× separately in forward and backward against MXFP8. The fixed comparison isolates the schedule change. Only the scale policy changes the arithmetic. The [standalone dynamic score](../coverage.csv) remains 21/30.

The experimental routed operator and `tune_situ_experts` both take `fixed_weight_scale=True` along with `square_weights=True`, `rotation_size=16` and `route_gradient="hidden"`. The default outer multiplier follows the current weights. At fixed 2⁻¹⁰ the gate-first and down-first schedules mix the X equalizer scan with both bank packs in a single grid. An empty `overlap_scan` keeps the original fixed path. All three retain per-square 4/6 selection. The scratch allocation for partial maxima shrinks to one FP32 value per token in the fixed grid.

## Tuning and correctness

Each card ran two eight-trial searches in one empty cache, fixed first and dynamic second. The numerical policies have separate context IDs. All 32 trial checks passed. All four selections matched the separately timed gate-first configuration. Both warm calls and fresh processes reloaded the winners without trials. Each compiled winner matched the corresponding separate pack on two fresh draws, including all gradients and the CUDA RNG state. Both scheduling orders passed exact byte tests, including misaligned inputs, poisoned outputs and replay on new data. A later forward using dynamic multipliers left the outstanding fixed path intact.

| Device | Cold fixed | Cold dynamic | Reload fixed / dynamic |
|---|---:|---:|---:|
| [GPU 0](btune0.json) | 15.47 s | 3.46 s | [0.86 / 0.79 ms](btune0_reload.json) |
| [GPU 1](btune1.json) | 15.66 s | 3.40 s | [0.83 / 0.95 ms](btune1_reload.json) |

The second search shares compiled kernels with the first. Reload measures the selection routine, excluding Python launch, compilation of the caller and validation. The short trial timings select schedules. The independent paired measurements above determine qualification.

## Whole-model training

Six D768 layers, 88,999,692 parameters, 35,915,532 active, H768 shared expert. Both NVFP4 arms also run NVFP4 QKV, O and shared SiTU with BF16 attention. MXFP8 uses MXFP8 forward and backward throughout the corresponding projections and SiTU layers. Model boundaries are BF16 with FP32 masters. The Muon arm uses independent logical matrices and AdamW on the remaining parameters. The comparison includes routing, gradient clipping and the optimizer. Pooled routing can couple token positions, so this is a recipe study.

All 18 trajectories completed. Each saw the same 4,608,000 ordered byte targets with 122,880 disjoint held-out targets per evaluation. The three seeds use a cyclic policy order. Each row gives three-seed means. Speed covers steps 101–600. Peak memory is the median of per-run steady peak allocations. Times from separate training runs cannot resolve subpercent differences reliably.

| Optimizer | Precision | Native loss | Accuracy | BF16 readout loss | k targets/s | Peak GiB | Clipped steps |
|---|---|---:|---:|---:|---:|---:|---:|
| AdamW | MXFP8 | 0.96092 | 70.314% | 0.96059 | 366.3 | 3.838 | 12.5% |
| AdamW | NV dynamic | 0.95969 | 70.377% | 0.95718 | 405.9 | 3.254 | 13.2% |
| AdamW | NV fixed | 0.95917 | 70.407% | 0.95687 | 406.6 | 3.256 | 13.7% |
| Muon | MXFP8 | 0.85625 | 73.481% | 0.85576 | 258.8 | 3.510 | 99.7% |
| Muon | NV dynamic | 0.87496 | 72.896% | 0.87127 | 278.0 | 2.929 | 98.9% |
| Muon | NV fixed | 0.87512 | 72.961% | 0.87103 | 278.5 | 2.928 | 98.8% |

The two GPUs ran different optimizers, GPU 0 Muon and GPU 1 AdamW. Compare throughput within optimizer. On both cards seed 713 dynamic ran in a fresh worker after the original process reached its recompilation limit on model nine before the first update. Both interrupted attempts produced only the initial evaluation. The fresh processes used about 0.15 GiB less peak allocated memory than the first two dynamic seeds. The raw files retain all measurements. There is no evidence for a 0.05 GiB cost of fixed scaling from the difference of the means.

### Is the scale responsible?

Loss differences below use fixed minus dynamic. The late mean averages steps 400, 500 and 600 inside each seed. A positive gap means worse loss.

| Optimizer | 711 | 712 | 713 | Mean | Late mean | One-sided 95% upper bound | Loss margin |
|---|---:|---:|---:|---:|---:|---:|---:|
| AdamW | +0.00023 | +0.00227 | −0.00406 | −0.00052 | +0.00017 | +0.00493 | 0.00414 |
| Muon | +0.00400 | −0.00193 | −0.00160 | +0.00016 | −0.00033 | +0.00577 | 0.00461 |

None of the six comparisons passed both paired bounds on loss and accuracy. Fixed scaling versus dynamic missed the loss bound under both optimizers. The observed effects are small and change sign across seeds. Three seeds cannot establish equivalence.

All 10,450,944 observed 16×16 weight-tile maxima across seven evaluations of the six fixed runs stayed inside the normal E4M3 scale range for both candidates. The largest magnitude was 0.08203125, far below 1.75 for /4 and 2.625 for /6. These are checkpoint observations, including initialization. Rounding error remains possible anywhere in range.

Against MXFP8, fixed NVFP4 gained 11.0% throughput on AdamW and 7.6% on Muon. Muon lost 0.52 percentage points of accuracy at equal tokens and retained a +0.01527 loss gap even under common BF16 evaluation. At equal measured training time its estimated loss gap was +0.00016, comparing 600 steps to about 565 MXFP8 steps via interpolation. The near-universal clipping under Muon also occurs with MXFP8. The [follow-up study](../e36_cross/README.md) isolates projection and feed-forward precision at this routing shape and traces the sources of the pre-clip norm.
