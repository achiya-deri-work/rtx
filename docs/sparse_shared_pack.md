# Shared expert backward and routed SwiGLU packing

[Paired measurements, schedules and kernel traces](sparse_shared_pack.json.gz) ·
[Graph tuning setup](sparse_graph_timing.md)

## Shared expert

The shared H256 expert ran **1.061–1.062× faster in training** on two RTX
5090s. This is the cost of adding one shared expert to the routed output.
The 303M encoder has no shared expert, so its throughput stays unchanged.

| GPU | Forward µs | Backward µs | Forward + backward µs | Backward speedup |
|---|---:|---:|---:|---:|
| 0 | 39.05 → 39.03 | 122.32 → 113.19 | 173.46 → 162.51 | 1.078× |
| 1 | 37.78 → 37.00 | 119.50 → 110.56 | 168.51 → 158.52 | 1.084× |

The control was the previous eight-trial CUDA graph winner. Both arms
use 7,680 tokens, width 768, the same MXFP8 saved product, independent
block-32 scales, and four-way FP32 split reductions. The compiled branch
includes the FP32 routed sum and BF16 output conversion. Each column
was measured separately. The output and gradients matched exactly.

* `saved_vector_pack="gate"` prepares the transposed gate weights and
  input in one CuTe launch. The activation derivative already supplies
  both gradient orientations. This alone improved training by about 2%.
* `"both"` also reads the down gradient once for its two independently
  scaled orientations, packs the transposed down weights and reblocks
  the saved activation in the same launch. Nsight Systems showed 13 → 11
  backward kernels. The new schedule uses native MMA128 down dX scales.
* The existing ping-pong forward beat the alternative gate and down
  projection tiles in the screen. Both measured arms run the same
  forward. Treat the small forward difference as timing variation.

Use `shared_backward_state="mxfp8"` and `shared_measurement_mode="outer_capture"`
when tuning for replay. Warm up outside capture. A fresh eight-trial
search selected `"both"` and a second process reused the winner. The
trial cap and saved-state defaults are unchanged. A prior cache hit
can still select the older plan. Use a fresh tuning directory to compare.

## Routed activation experiment

The [direct NVFP4 and MXFP8 pack](sparse_dual_pack.md) follows this probe through the complete experts and training step.

A separate probe uses 60 routed experts with 512 slots each and H256.
The candidate produces the usual BF16 SwiGLU product for NVFP4 forward
and independently packs that same rounded product across 32 tokens
for MXFP8 down dW. The derivative skips its product read and transpose.
The packed operand would take 7.73 MiB per layer in place of the 15 MiB
BF16 product if that product could be released after forward. The probe
keeps both for verification and does not measure training peak memory.

| GPU | Forward through down µs | Activation backward µs | Combined µs | Combined speedup |
|---|---:|---:|---:|---:|
| 0 | 68.67 → 80.03 | 35.91 → 22.55 | 126.33 → 117.61 | 1.076× |
| 1 | 67.71 → 79.21 | 34.91 → 20.51 | 125.52 → 117.21 | 1.074× |

Preparing the operand early costs about 11.5 µs in forward. It removes
13–14 µs from the isolated derivative. The combined replay alternates
the two phases and has different cache behavior from repeating either
phase alone. Including partial maxima during activation yielded 1.080×
on each GPU, too close to distinguish from the simpler variant here.

The control compiles SwiGLU, outer scaling and the NVFP4 down projection
together. The combined measurement replays that forward and the activation
backward with a fixed synthetic dH. It excludes routing, other GEMMs,
the down weight-gradient GEMM and the optimizer. The BF16 product, down
output, MXFP8 payloads and scales matched on the frozen input and a changed
replay. This remains a benchmark experiment. The training recipe is unchanged.

## Reproduction

Set `FIXTURE` to the [block-4 fixture](sparse_stack.md) and `OUT` to a fresh directory. Timings used Torch 2.15.0+cu132
and CuTe DSL 4.9 on SM120. Each arm has 16 samples of 128 replays, in
`ABBABAAB`, `BAABABBA`, `BAABABBA`, `ABBABAAB` order with four-second gaps.
Speedups use the reciprocal of the median group latency ratio. In the archive, numbered keys end in the GPU index.
The JSON includes the input hash, exact control plan, selected plan and raw samples.

```bash
export CUDA_VISIBLE_DEVICES=0
mkdir -p "$OUT"
gzip -dc docs/sparse_shared_pack.json.gz > "$OUT/study.json"
python -m benchmarks.profile_sparse_shared --variant pack_pair \
  --winner "$OUT/study.json" "$FIXTURE" "$OUT/shared.json"
python -m benchmarks.sparse_activation_dw --with-down \
  "$FIXTURE" "$OUT/routed.json"
```

Use `--variant transpose_pair` for the gate-only comparison. Omit
`--with-down` to isolate the activation and derivative, or append
`--peaks` to reduce partial maxima during activation.
