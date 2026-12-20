# RMSNorm feeding MXFP8 SwiGLU

19 December 2026 · RTX 5090 · Torch 2.14.1+cu132 · SM120

[API and example](../mxfp8_mlp.md#pre-norm-swiglu) ·
[Raw timings, memory samples and numerical checks](rms_mlp.json.gz)

Use `checkpointed` to reduce the activation storage that scales with depth.
The two measured shapes showed a forward gain of about 4% and effectively
unchanged forward plus backward time. Dual output offered no clear speed
advantage on either shape. Existing MLP calls keep their original behavior.

## What runs

A CuTe warp reduces a row of BF16 residuals in FP32, writes the inverse
RMS, applies the affine in FP32 and rounds through BF16. Groups of eight
lanes cover 32 features. In dual and checkpointed modes each group derives
an E8M0 scale and writes E4M3 values directly. The kernel uses vector
loads and ordinary stores. It needs no staging of the full hidden width
in GEMM shared memory.

The prepared gate/up GEMM reads the packed activation and scales. It
packs its weight separately, preserving interleaved gate and up rows.
Standard mode lets the existing quantizer pack activations and weights
together. Fusing activation packing therefore saves a BF16 read, but
the weight preparation kernel still runs. Input and output buffers stay
distinct during GEMM because other CTAs can still read the input.
PyTorch owns scratch and can reuse storage after the last consumer.

Checkpointed mode also skips writing the dense normalized activation.
The saved residual and FP32 inverse RMS reconstruct it for the existing
backward kernels. Inductor generated a separate pointwise reconstruction
in the inspected compiled graph. The temporary explains why the isolated
MLP peak did not drop. Full fusion into backward packing remains open.

## Paired measurements

Each row compares against compiled FP32 PyTorch RMSNorm with BF16 output
feeding the existing MXFP8 SwiGLU. All inputs have 16,384 rows. Hidden
width is twice model width. Both sides use BF16 parameters for projections,
FP32 normalization parameters, recomputed gate/up intermediates, the
same inputs and upstream gradient, and the same static GEMM policy.
The joint timing includes the forward and gradients for the residual,
affine and both weight matrices. It excludes optimizer and data loading.

| Width | Policy | Forward ms | Forward speedup | Joint ms | Joint speedup |
|---:|---|---:|---:|---:|---:|
| 768 | standard | 0.3643 | 0.990× | 1.6808 | 1.001× |
| 768 | dual | 0.3638 | 0.990× | 1.6840 | 0.998× |
| 768 | checkpointed | 0.3447 | 1.044× | 1.6892 | 0.995× |
| 1,536 | standard | 1.2690 | 1.012× | 5.3745 | 1.000× |
| 1,536 | dual | 1.2663 | 1.014× | 5.3800 | 0.999× |
| 1,536 | checkpointed | 1.2337 | 1.042× | 5.3792 | 1.000× |

Each pair uses `ABBABAAB → BAABABBA → BAABABBA → ABBABAAB` with four
seconds between groups. Each sample averages eight warmed CUDA graph
replays, with 16 samples per arm. Times are medians. Speedup is the
reciprocal of the median group latency ratio. For checkpointed forward
the four ratios were 0.957, 0.959, 0.962, 0.956 at 768 and 0.960, 0.960,
0.960, 0.959 at 1,536. All joint changes were below the 2% screen.
At 1,536 the joint measurements varied in direction with group order.

All three new modes agreed exactly on outputs and all four gradients
in the compiled benchmark at both widths. Against the PyTorch RMSNorm
composition the largest relative L2 difference was below 0.00025 across
these outputs and gradients. The RMS reduction order differs. This is a
one-step numerical comparison. Training convergence remains untested.
The archived hashes identify the files at publication. After timing,
unused one-element output placeholders became empty tensors and checks
for alignment and scale shape were added. The measured inputs are aligned
and use the same CuTe kernels.

## Memory

The following excludes the caller's existing input, weights and result.
Standard and dual retained 24 MiB at width 768 or 48 MiB at width 1,536,
plus 64 KiB for inverse RMS. Checkpointed retained just the 64 KiB beyond
those existing tensors. All eight repeated gradient calls per arm returned
to the same live allocation. A residual that would otherwise go out of
scope still has to stay live for backward.

For the [307M encoder](training_memory.md), only the MLP sublayers changed.
The attention sublayers retained their original MXFP8 policy with BF16 O.
Each mode used a fresh process, 16,384 tokens, three warmups and seven
synchronized training steps including AdamW at zero learning rate.

| Mode | Allocated after forward (GiB) | Peak allocated (GiB) | Median step (ms) |
|---|---:|---:|---:|
| Existing composition | 8.485 | 8.940 | 160.48 |
| Standard | 8.487 | 8.942 | 159.12 |
| Dual | 8.488 | 8.943 | 159.66 |
| Checkpointed | 7.879 | 8.381 | 159.03 |

Compared with standard, checkpointed reduced live memory by 623 MiB and
peak by 575 MiB. The 48 MiB difference corresponds to one reconstructed
activation. The encoder timings are separate screens. Use the paired
measurements above for the sublayer speed comparisons.

## Directional reconstruction on ping-pong GEMMs

20 December 2026 · RTX 5090 · Torch 2.15.0+cu132 · CuTe 4.9
[Raw comparison](rms_pingpong.json.gz)

With `norm_policy="checkpointed_fused"`, one warp reads each 32×32
residual tile. It rebuilds BF16 values in registers from the FP32 inverse
RMS and affine. The gate replay uses independent feature-axis MXFP8 blocks.
A warp transpose supplies independent token-axis blocks to gate/up dW.
Neither operand is quantized from the other. Full backward avoids writing
a reconstructed BF16 matrix. Partial gradients can still use the dense path.

Each run used 16,384 tokens, hidden width 2D, four warps, fullgraph Inductor
and manual CUDA graph replay. Both sides used the same ping-pong MLP
schedule. A was compiled PyTorch RMSNorm followed by MXFP8 SwiGLU. B was
the checkpointed producer with fused reconstruction. The shared forward
was timed once. The joint boundary includes all four gradients and excludes
the optimizer. The two widths ran on different RTX 5090s.

| D | Forward A/B | Forward + backward A/B | Peak above base A → B | Retained reduction |
|---:|---:|---:|---:|---:|
| 768 | 1.050× | 1.028× | 254.8 → 244.6 MiB | 24 MiB |
| 1536 | 1.048× | 1.015× | 514.1 → 498.1 MiB | 48 MiB |

The 1536 joint result lies inside the 2% tolerance, with timing variation
between orders. At 768 all four groups agreed. Plain checkpointed backward
gave 0.994× and 1.000× respectively. Both checkpointed variants retained
64 KiB beyond the pre-existing residual, weights and output. They produced
bit-identical outputs and all four gradients to each other on these inputs.
The benchmark preceded a host-side validation and buffer ownership cleanup.
These measurements do not establish a whole-model speedup.

## Reproduce

Put the GPU benchmarking skill's `paired_bench.py` on `PYTHONPATH`.
The scripts use one GPU and exclude compilation from measured steps.

```bash
export CUDA_VISIBLE_DEVICES=0
python -m benchmarks.bench_rms_mlp 768 rms768.json
python -m benchmarks.bench_rms_mlp 1536 rms1536.json
python -m benchmarks.bench_rms_mlp 768 ping768.json --pingpong
python -m benchmarks.bench_rms_mlp 1536 ping1536.json --pingpong
for mode in recompute rms_standard rms_dual rms_checkpointed
do
    python -m benchmarks.packed_training_memory vit "$mode" 16384 "vit-$mode.json"
done
python -m pytest -q tests/test_rms_mlp.py
```

Validation covered 206 distinct cases per Torch version (2.14.1 and
2.15.0, both cu132), including 16 focused RMSNorm tests, prepared operand
execution, MLP replay and checkpointing. The original combined 2.15 run
stalled. Running the suites in separate processes with
`TORCHINDUCTOR_COMPILE_THREADS=1` passed. The cause of the stall is
unresolved. An extra misaligned-view check ran separately on both stacks.
