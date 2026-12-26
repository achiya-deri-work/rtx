# Diagnosing the E32 backward gap

Use the [original training and replay protocol](../gradients/protocol.md). The bidirectional TinyStories model has 49.1M parameters, six D512 blocks, eight 64-wide heads, one shared H512 SiTU and 32 routed H128 experts with top four selection. Both residual branches have RMS prenorm. Q and K use RMSNorm, rotary tables stay FP32 and attention runs in BF16. Sinkhorn operates independently on each 512-byte sample and QB and repair pool 16 samples. Neither attention arithmetic nor routing scope changes between arms.

Each run uses 1,500 updates of 8,192 positions and 1,232 masked targets. Seeds 741–743 use the same byte order and masks. The optimizer and initialization for each matched pair stay fixed. AdamW runs on HOME GPU 0 and the five-step Muon plus AdamW recipe on GPU 1. Both are RTX 5090s. MXFP8 is a comparison precision with its own errors. No part of the study uses an exact derivative as ground truth.

## Training interventions

[Training script](../../../../benchmarks/masked_e32_periods.py) · [Switch definitions](../../../../benchmarks/masked_e32_gradients.py)

All new interventions retain the NVFP4 forward. The diagnostic graph computes both local derivatives and selects on device. The alternative derivative includes local SiTU recomputation. The baseline, full replacement, O input and routed weight controls come from the previous study. Each temporal intervention reproduces the first 64 records of the corresponding control exactly. The forward score and accuracy of update 65 must also match before the two backward paths diverge.

| Key | When MXFP8 supplies derivatives | Which derivatives |
|---|---|---|
| early | 1–64 | All |
| late | 65–1,500 | All |
| early_out_dx | 1–64 | O projection input only |
| early_routed_dw | 1–64 | Routed gate, up and down weights only |
| experts | Throughout | Shared and routed dX and dW, plus selected routing scores |
| attention | Throughout | QKV and O dX and dW |

We chose step 64 because the [previous head counts](../gradients/spikes.csv) show no further crossings at the sampled steps starting at 96. The split is exploratory. The two periods differ in both length and optimization state. The late intervention tests whether the initial damage is recoverable. It cannot measure sensitivity per step.

The primary readout uses 157,696 additional held-out masked bytes at update 1,500. The common readout scores the same weights with the MXFP8 graph and can also change routing. The secondary endpoint averages the native losses at 1,128 and 1,500 on the older 19,712-target window. These reuse the same training trajectories. Report arithmetic means across three seeds and paired changes versus standard NVFP4. A negative change favors the intervention. Three seeds give limited precision, especially for the small changes.

## Magnitude and direction

[Reconstruction](../../../../benchmarks/report_masked_e32_periods.py) reads the [common-state replays](../gradients/README.md). An early V spike is a head with raw weight-gradient norm over 1.10 times that of the MXFP8 backward at the same NVFP4 weights. For each switch count all crossings again and separately sum squared discrepancies over the heads flagged by the native backward. This keeps the denominator fixed.

For each logical matrix with reference update u and trial update v, the contribution from different lengths is (‖u‖ − ‖v‖)². The remainder of ‖u − v‖² is 2‖u‖‖v‖(1 − cos θ). Sum the two components separately across matrices before taking the fraction from direction. Zero vectors contribute only to the length term. This distinguishes changes in direction from magnitude changes that would cancel in an overall norm. Report the median over sampled states per window.

## Muon replay

[Solver diagnostic](../../../../benchmarks/masked_e32_spectrum.py) restores the same NVFP4 parameters, optimizer state, expert maxima, batch and RNG before supplying either MXFP8 or NVFP4 derivatives. It checks exact assignments and scores, replayed gradient and update statistics, all 1,500 native training records and final original-window validation. The probe never advances the training trajectory. It runs at steps 1, 4, 16, 32, 64, 384, 756, 1,128 and 1,500.

Use BF16 Nesterov inputs reconstructed from clipped gradients and the recorded FP32 moments. Keep each V head and each expert gate, up and down logically separate. Orient matrices with the shorter axis first. Normalize by the matrix Frobenius norm floored at 1e−7. For the diagnostic, run the same five polynomial iterations in FP32 with TF32 disabled. For X and G = XXᵀ, one iteration is 3.4445 X + (−4.775 G + 2.0315 G²) X. Compare against the actual master update after removing decoupled weight decay and dividing by the signed step size. The FP32 solve helps distinguish sensitivity of the polynomial from additional rounding in the production solve. Only the actual solve affects training.

For each matrix, diagonalize the small Gram matrix of the normalized reference input. Keep the leading modes covering at least 99% of reference energy. Measure the share of squared differences in the remaining modes by projecting onto the same basis at every stage. The basis belongs to the reference alone. It can include modes that have appreciable energy under the alternative gradient. Entries with no reference signal are counted separately. Rank is averaged over active matrices. This diagnostic localizes a discrepancy and does not by itself predict the effect on loss.

## Single-pass rounding

[Timing and training harness](../../../../benchmarks/masked_e32_nearest.py) · [Numerical and schedule tests](../../../../tests/test_masked_e32_periods.py)

Use the optimized [shared and routed schedules](../stack/README.md) with the ordered embedding, grouped Muon, narrow repair and [inline scale rounding](../../masked_dense/refresh/rounding/README.md). The candidate uses a fixed threshold of 0.5 instead of an independent uniform draw for each E4M3 gradient scale, with exact midpoint ties going down. It retains MS-EDEN, the FP4 payload calculation, signs, outer factors and RNG reservations. The specialization affects both dX and dW for QKV, O, shared SiTU and routed SiTU. The scoped override applies during warmup and CUDA graph capture only.

Use 12 initial steps and 16 timing samples of 93 consecutive updates per arm. Each of four groups gives every pair ABBABAAB, BAABABBA, BAABABBA and ABBABAAB in sequence, complemented for reversed runs. Validate outside timing and wait four seconds between groups. Wall times include complete updates and metric readback. Phase events measure the final replay of each sample. For each group divide the median control time by the median candidate time. Aggregate as the reciprocal median of inverse ratios. Setup allocation is incremental on the first seed only. Later seeds reuse captured storage with fresh model parameters, optimizer state, batches and RNG.

## Reproduction

Start in the [HOME environment](../gradients/protocol.md#reproduce) with the same data shard. Set `board` to 0 or 1 and `out` to a fresh shared directory. Run each board independently with one worker at a time.

```bash
export CUDA_VISIBLE_DEVICES="$board" PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3 MAX_JOBS=2
python -P -m benchmarks.masked_e32_periods "$board" "$out"
if [ "$board" = 1 ]; then python -P -m benchmarks.masked_e32_spectrum "$out"; fi
python -P -m benchmarks.masked_e32_nearest "$board" "$out"
```

After both finish, use `python -P -m benchmarks.report_masked_e32_periods --root "$out"`. Run `python -P -m pytest -q tests/test_masked_e32_periods.py tests/test_masked_e32_gradients.py` to check the archived measurements, switches, spectral arithmetic and GPU scale bytes.
