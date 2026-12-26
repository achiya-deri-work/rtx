# How we isolated the V weight gradient

[Training and matched states](../../../../benchmarks/e32_v_weight.py) · [Training audit](../../../../benchmarks/report_e32_v_weight.py) · [Solver replay](../../../../benchmarks/e32_v_solver.py) · [Solver audit](../../../../benchmarks/report_e32_v_solver.py)

## Which derivative changes?

For projected attention output Y = A Wᵀ, backpropagation computes the input derivative dA = dY W and the weight derivative dW = dYᵀ A. The former changes the signal that flows into V. Changing the latter affects future weights. Global clipping uses all raw derivatives, so its multiplier can change even for weights left in the original precision.

The [bidirectional E32 recipe](../gradients/protocol.md) has width 512, six blocks, eight 64-wide heads and 32 routed H128 experts with top four selection. It uses RMS prenorm, QK RMSNorm, FP32 rotary tables, BF16 attention and SiTU. Each batch contains 16 sequences of 512 bytes. Sinkhorn runs per sample, then quota balancing and repair pool all 8,192 tokens. The experiment keeps the same AdamW and Muon plus AdamW recipes, masks, update schedule and initialization per seed. No change to a production kernel is required.

We tested all eight combinations of three independent switches to MXFP8 weight gradients in every block.

| Switch | Rows affected |
|---|---|
| QK | First 1,024 rows of the fused QKV weight |
| V | Last 512 rows of that weight |
| O | The entire 512 × 512 output weight |

The selector runs before clipping. Both backward products are computed at the same inputs using the upstream gradient from the NVFP4 path. The selected rows form one parameter gradient. Input derivatives, SiTU and the forward path keep their NVFP4 rules. Keeping both paths live gives a diagnostic of training sensitivity. The graph would exaggerate the cost of a native implementation.

We reused the full NVFP4 and MXFP8 controls from the [first study](../gradients/README.md) and the QKV-only and O-only dW interventions from the [projection study](../projections/README.md). Five new settings per optimizer and seed give 30 new trajectories. The original QKV-only switch is an independent check of the combined QK and V selectors.

## Matched states versus training from scratch

For each optimizer and seed we replayed the entire standard NVFP4 trajectory and compared the eight choices at 25 pre-update states. We restored the weights, FP32 masters, moments, counters, expert maxima, cursor and RNG for each choice. Each had to reproduce the same loss, accuracy, expert assignments, routing scores and ending RNG. The unmodified update ran twice. Only the last copy entered the continuing trajectory. Every training record and the final held-out metrics had to agree with the original.

At each matched state we verified the exact gradient tensors for the recorded projections, shared and routed weights and two router matrices. Each mixed projection gradient had to equal the corresponding rows from the all-projection and zero-projection switches. The archive also compares per-matrix squared norms and differences with the original dW, QKV, O and NVFP4 replays. The reference used to measure disagreement changes **all backward** to MXFP8 on the same forward state. MXFP8 itself has rounding error.

Each training trajectory instead advances with its own updated weights and assignments. It must reproduce its own first matched update and finish with the control RNG and finite state. It sees 12,288,000 positions and 1,848,000 masked targets over 1,500 updates. The primary metric is nats per hidden byte on 157,696 additional targets. For a common readout, copy the learned parameters into the MXFP8 evaluator and restore its previous weights after scoring. The secondary comparison averages the original 19,712-target validation losses at updates 1,128 and 1,500. These windows share training histories.

Each conditional effect subtracts the loss with one switch off from the loss with it on, holding the other two switches fixed. Average the four effects within each seed first. We report paired sample standard deviations and the range of two-seed means. There are only three seeds. The four backgrounds, 25 sampled states and two windows do not multiply this replication count.

## Where does the optimizer amplify disagreement?

The [original matched derivative archive](../gradients/stages.csv) gives two additional interventions. The dW arm restores all projection and SiTU weight gradients. The dX arm restores all their input derivatives and the selected routing-score derivative. The latter changes the gradient arriving at each weight derivative. Both retain the NVFP4 forward. These broader controls differ from the eight projection-only row choices above.

For an observed vector g and reference r, relative error is ‖g−r‖ / ‖r‖. Pool squared norms within each group before division. At each state measure the fractional drop in squared error from switching one set of derivatives as 1 − ‖gₛ−r‖² / ‖gₙᵥ−r‖². The two drops can interact and need not add to one. Summaries use the median across matched states. The early comparison covers the ten samples through step 64 per seed, and the late comparison uses eleven samples from step 384 onward. Actual master updates here include weight decay.

The separate Muon replay uses steps 1, 16, 32, 64 and all eleven late samples. It preserves the actual BF16 Nesterov tensors and applies the same five Newton–Schulz iterations separately in FP32. We remove weight decay and the learning-rate multiplier from the measured optimizer step for comparison. We keep V as 48 independent 64 × 512 heads and O as six 512 × 512 matrices. Every raw, clipped, momentum, Nesterov, master and visible update statistic must match the original replay. The standard solve is also checked against the [earlier spectrum study](../periods/README.md) on overlapping steps.

For each reference Nesterov matrix R, split its left singular directions into a leading set explaining at least 99% of squared norm and the remaining low-energy set. Let P be the orthogonal projector onto the latter. For a candidate Y, compute E = Y − R. Rerun the FP32 solve from both R + PE and R + (I − P)E, including independent norm normalization. These artificial inputs test the effect of keeping each component of the error. The ratios in [subspaces.csv](subspaces.csv) use the unsplit FP32 solve's squared disagreement as denominator. The nonlinearity means the two ratios need not sum to one. This is an offline intervention requiring a reference and an eigendecomposition. It has no role in the actual optimizer or training loop.

## Reproduction

From the repository root, use the [original environment and corpus](../gradients/protocol.md#reproduce). Pick a fresh output directory shared between workers. Run once on each idle HOME RTX 5090 using board 0 for AdamW and 1 for Muon.

```bash
export CUDA_VISIBLE_DEVICES="$board" PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3 MAX_JOBS=2
python -P -m benchmarks.e32_v_weight "$board" "$out"
if [ "$board" = 1 ]; then python -P -m benchmarks.e32_v_solver "$out"; fi
```

After both workers finish, run the following against that directory. The tests check the archived results under this document's directory.

```bash
python -P -m benchmarks.report_e32_v_weight --root "$out"
python -P -m benchmarks.report_e32_v_solver --root "$out"
python -P -m pytest -q tests/test_e32_v_weight.py tests/test_e32_v_solver.py
```
