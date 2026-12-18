# Four extra bits for Q/K backward

Use `backward_state="residual"` when you want more accurate prologue gradients
and can afford half a byte per channel on top of the MXFP8 output. Keep
`"output"` for minimum storage. The eight-seed study found no consistent
loss penalty large enough to justify changing the default. Use `"input"`
when the affine or rotation can be singular or poorly conditioned.

```python
import rtx

layer = rtx.RMSNormRoPEScale(
    num_heads=8, head_dim=64, output_format="mxfp8",
    backward_state="residual", device="cuda",
)
qm, km = layer(q, k, sin, cos)
```

The [public module and function](../qk_prologue.md) support the same option.
It applies to the row-scaled prologue at D32, D64 and D128. The private
square-scaled producer has a different format and does not support this mode.

## What changes

The forward kernel already computes a scaled FP32 RoPE output before
rounding to E4M3FN. For each element, it records the difference from that
rounded value in units of one sixteenth of the local E4M3 spacing. The
nearest integer is clipped symmetrically to [−7, 7] and stored with bias 8.
One byte holds the low and high channels of a split-half RoPE pair. The
unit is fixed below the smallest normal E4M3 value. Backward reads that
byte, corrects both values in registers, then applies the E8M0 scales.
The corrected values feed both inverse RoPE and the RMSNorm projection.
Every mode retains the original FP32 inverse RMS.

The correction stays private to autograd. The public payload and scale
bytes matched exactly across all three modes with fixed forward schedules.
The tuner has separate keys for the new kernels. Independently tuned
schedules can reorder FP32 operations near rounding boundaries. No-grad
execution skips the correction.

## Local gradient error on a trained encoder

The seed 843 residual checkpoint supplied actual inputs and attention
gradients from four validation windows across all 18 layers. Each replay
held the upstream gradients fixed. The reference used PyTorch FP32 RMSNorm,
affine, RoPE and autograd, with the same BF16 input-gradient boundary.
Each percentage is the L2 norm of the concatenated difference divided by
the L2 norm of the concatenated reference. These are local derivative errors.

| Backward state | D64 bytes per token/head per branch | dQ input | dK input | Affine | Log gain |
|---|---:|---:|---:|---:|---:|
| Output | 70 | 1.774% | 3.625% | 3.309% | 0.930% |
| Residual | 102 | 0.198% | 0.332% | 0.252% | 0.068% |
| Input | 198 | 0.626% | 0.969% | <0.001% | <0.001% |

Input-saving recovers the original normalized activation but still uses
the packed output for the RMSNorm dot product. Correcting the dot product
explains how residual can improve dQ and dK even over input-saving.
The affine and log-gain gradients remain most accurate with the input.

**Epsilon had little effect here.** Sweeping it from 1e−8 to 1e−3 changed
output-only dK error from 3.6246% to 3.6239%. Replacing learned channel
weights with ones gave 3.4924%. The largest observed ratio of paired affine
magnitudes was 1.212. Artificially dividing the first half of each affine
by 16 raised the maximum ratio to 18.71 and output-only dK error to 11.62%.
Residual reduced this stressed error to 0.89%. Uneven weights can amplify
rounding, but the trained weights in this checkpoint were well conditioned.

[Gradient summary](gradients.json) · [Per-layer errors and reference norms](gradients.json.gz)

## Paired training

The [packed encoder protocol](../saved_glu/README.md) uses a 40.26M-parameter
bidirectional byte model, BF16 projections and BF16 attention after decoding
row-scaled MXFP8 Q/K. It isolates the prologue from attention arithmetic.
Each of the 24 runs trained for 2,048 updates on 8,388,608 positions. All
arms within a seed matched initial parameter and training stream hashes.
The same 157,071 masked targets were scored in 256 windows. Lower is better.

| State | Common BF16 bits | Native MXFP8 Q/K bits | Paired Δ common vs input | Sample SD of Δ |
|---|---:|---:|---:|---:|
| Input | 1.399471 | 1.400894 | 0 | — |
| Output | 1.400219 | 1.401637 | +0.000749 | 0.007326 |
| Residual | 1.399030 | 1.400546 | −0.000441 | 0.005860 |

The first four output-vs-input pairs averaged +0.006141 bits. The next
four averaged −0.004644. Residual beat output on five of eight seeds,
averaging −0.001189 bits with paired SD 0.005230. These differences are
small relative to training variation. The study establishes a local
gradient improvement. Long-run convergence, image encoders, causal training
and the quality of fully MXFP8 attention remain outside this comparison.

[Seed-level results](summary.json) · [Training histories and validation windows](training.json.gz)

## Memory and time

One RTX 5090 ran the same seed 843 checkpoint, packed 4,096-position batch
and loss for all modes. Eager memory is the incremental live allocation
after forward and the peak through backward relative to the loaded model.
The forward/backward timings include loss and exclude data delivery,
gradient clipping and the optimizer. They use warmed CUDA graph replay,
fixed schedules and five replays per event sample.

| Mode | Live MiB | Peak MiB | Median forward + backward |
|---|---:|---:|---:|
| Output | 1237.92 | 1278.88 | 15.614 ms |
| Residual | 1273.92 | 1314.88 | 15.676 ms |
| Input | 1381.92 | 1422.88 | 15.651 ms |

Each comparison used A for the baseline and B for residual in the order
`ABBABAAB`, `BAABABBA`, `BAABABBA`, `ABBABAAB` with four-second gaps.
The paired residual medians were 15.676 ms against output (+0.39%) and
15.677 ms against input (+0.16%). The extra 36 MiB matches
18 layers × 2 branches × 4096 tokens × 8 heads × 32 bytes. These timing
results apply to this workload and GPU. [Current results](backward_profile.json)
and [original measurements](timing.json).

### Why reconstruction used to be slower

The encoder already computes the BF16 input. Saving it keeps a reference
alive and backward reads it again. Reconstruction skips that read. Both
paths still load the packed output for the RMSNorm projection. A separate
Nsight Compute replay of the original D64 query backward kernel measured
11.75 MB of DRAM reads with input saving, 7.56 MB with output-only and
8.61 MB with residual. The inverse also performed more arithmetic,
including FP32 divisions. These are main-kernel counters for one branch,
not total model traffic.

The original Nsight Systems trace showed that the main kernel actually
took less time in output-only mode. The invertibility guard cost 1.13 µs
for a flag reduction and 4.85 µs for an asynchronous assertion per branch.
Moving the assertion into the block that checks the transform eliminated
both launches, or 72 launches across Q and K in this 18-layer model.
The private paired square producer still uses its separate guard.

| Query backward including reductions | Original | In-kernel check |
|---|---:|---:|
| Input | 14.26 µs | 14.25 µs |
| Output | 20.07 µs | 14.26 µs |
| Residual | 20.91 µs | 14.54 µs |

These CUDA-event medians use 18 sets of BF16 inputs shaped [4096, 8, 64],
16 samples and ten graph replays per sample. Run
`python -m benchmarks.profile_qk_inverse` to repeat. Pass `--profile --layers 8`
for a CUDA profiler range with NVTX labels. The counters used one layer
and filtered the three `_backward` launches in input, output, residual order.

The guard change also reduced backward time at the other sampled widths.
Input-saving can still be faster on some shapes because the inverse uses
more instructions and registers. These are fixed schedules, with tuning
disabled to isolate the change.

| Tokens × D, eight query heads | Input µs | Output µs before → after | Residual µs before → after |
|---|---:|---:|---:|
| 512 × 32 | 3.88 | 9.90 → 4.23 | 9.91 → 4.32 |
| 512 × 64 | 4.55 | 11.14 → 5.17 | 11.26 → 5.27 |
| 4096 × 128 | 22.56 | 30.05 → 24.64 | 28.64 → 25.64 |

Separate interleaved runs compared the old and new guard within each mode.
Full encoder forward and backward fell from 15.885 to 15.619 ms for output
and 15.955 to 15.685 ms for residual. Loss and all 146 parameter gradient
tensors matched exactly at the fixed checkpoint and batch. The training
study above used the original guard.

## Reproduction

Use the [FineWeb-Edu preparation instructions](../byte_attention/fineweb/README.md)
and Torch 2.15.0+cu132. Run from the repository root with a fresh directory.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0
for seed in {841..848}; do
    python -m benchmarks.train_saved_glu --seed "$seed" --corpus fineweb.npy \
        --arms qk_input qk qk_residual --output runs/qk --save-weights
done
python -m benchmarks.report_qk_residual runs/qk --output runs/results
for mode in grad timing; do
    opts=()
    if [ "$mode" = timing ]; then opts+=(--timing); fi
    python -m benchmarks.check_qk_residual --corpus fineweb.npy \
        --weights runs/qk/bidi_silu_843_qk_residual.pt --output "runs/$mode.json" "${opts[@]}"
done
python -m pytest -q tests/test_qk_{residual,prologue,prologue_autotune}.py
```

To rebuild the summary without a GPU, run
`python -m benchmarks.report_qk_residual docs/qk_residual/training.json.gz --output /tmp/qk-report`.
The first eight control records were reused from the [original study](../saved_glu/encoder.patch.gz).
The [new control](base.patch.gz) and [residual](src.patch.gz) training sources
are separate compressed patches against `da1362a4611f922c37076a61a3e1d225d004fce4`.
Apply one patch at a time to a clean checkout with `gzip -dc <file> | git apply -`.
Raw training records contain the source and input hashes. Checkpoints remain
local and can be regenerated with the training command.
