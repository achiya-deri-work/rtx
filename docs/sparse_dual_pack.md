# Saving the MXFP8 down-projection operand during SwiGLU

[Paired measurements](sparse_dual_pack.json.gz) · [First packing experiment](sparse_shared_pack.md) · [303M recipe](sparse_recipe.md)

Use `--swiglu-pack power2_mxfp8` with the H256 NVFP4 SwiGLU trainer and
forward weight packing. It is opt-in. Use `power2` for the same row scaling
with a BF16 save. The default `separate` uses one outer scale across all
routed products.

The CuTe kernel evaluates SwiGLU in FP32 and rounds once to BF16. Each warp
packs one row into NVFP4 with a power-of-two outer factor. A block stages
32 rows in 16 KiB of shared memory and independently packs their transpose
into MXFP8, using one scale per feature per 32 tokens within an expert.
The down weight gradient consumes that operand directly. The activation
derivative still uses the original BF16 gate and up values. Neither path
reconstructs its input from NVFP4.

For 60 experts × 512 slots × 256 features, the saved product shrinks from
15 to 7.73 MiB per layer including scales. That frees 58.125 MiB of saved
products over eight blocks. Peak training memory depends on other live
buffers. Both row variants use the same down-weight schedule with 16
values per lane, 16 warps and six persistent waves.

## Measurements

| Scope vs separate packing | GPU 0, µs | GPU 1, µs | Speedup |
|---|---:|---:|---:|
| SwiGLU through down, forward | 68.19 → 64.03 | 67.23 → 62.08 | 1.084–1.089× |
| Activation derivative | 37.16 → 22.54 | 34.55 → 20.52 | 1.650–1.679× |
| Those two operations combined | 126.22 → 104.21 | 125.38 → 104.00 | 1.211–1.216× |
| Complete expert forward | 150.86 → 154.08 | 148.48 → 151.25 | 0.978–0.981× |
| Complete expert forward and backward | 597.75 → 581.78 | 598.02 → 580.41 | 1.027–1.031× |

Holding row scaling fixed isolates the effect of preparing the down
weight-gradient operand early. Compared with `power2`, dual packing took
2.7–3.0% longer in complete expert forward. The combined pass was within
0.4% on both GPUs. The main benefit at fixed scaling is saved memory.

The isolated graph starts with a precomputed gate/up output. The complete
expert graph starts with tokens and frozen routes, runs gate/up, SwiGLU,
down and combine, and computes all four gradients in the joint timing.
The isolated backward times only the activation derivative with a fixed
synthetic gradient. Each column is timed independently.

Nsight Systems showed why the isolated win shrinks. On repeated complete
expert forwards, the compiled control consumed freshly produced gate/up
values in about 7 µs. Replaying just the latter part of the graph took
about 17 µs for that same operation. The two measurements have different
input reuse. Use the complete expert numbers for dispatch decisions.

## Full steps and numerical checks

| Control | GPU | Control step | Dual step | Speedup | Relative gradient L2 difference |
|---|---:|---:|---:|---:|---:|
| Tensor scaling, BF16 save | 1 | 18.839 ms | 18.680 ms | 1.009× | 10.38–19.45% |
| Row scaling, BF16 save | 0 | 19.056 ms | 18.977 ms | 1.004× | 0.56–0.87% |

Compare within each pair. Both changes are below the 2% performance
threshold. Three of four timing groups favored dual packing against
tensor scaling. All four favored it at fixed row scaling.

On eight training windows, row-scaled losses matched exactly. The gradient
differences were comparable to repeat variation within an arm (0.57–0.89%).
Switching from tensor to row scaling changed losses by up to 0.00413 and
moved gradients well beyond repeat variation. Keep the default for
reproducing the original training recipe.

On the frozen fourth block and a changed replay, the output and gradients
for X, gate/up weights, down weights and route weights matched both
controls exactly. Separate byte checks cover the forward operands and
the MXFP8 transpose for 128, 384 and 512 slots.

All measurements used Torch 2.15.0+cu132 and CuTe DSL 4.9 on RTX 5090s.
Each comparison used four groups in ABBABAAB, BAABABBA, BAABABBA,
ABBABAAB order with four-second gaps. Times are medians over 16 samples
per arm. Speedup is the reciprocal of the median paired group time ratio.
Samples averaged 128 isolated, 32 complete expert or 10 full-step replays.
The checkpoint was seed 841, step 12,000 of arm D. Full steps included
clipping, compact AdamW and scale refresh with learning rate zero. These
are frozen measurements. Convergence with the new option remains untested.

## Reproduce

Set `CUDA_VISIBLE_DEVICES` to one idle device, `FIXTURE` to the trained
[block-4 input](sparse_stack.md) and `CHECKPOINT` to the arm D checkpoint.
Run from the repository root with the study corpus available.

```bash
python -m benchmarks.sparse_activation_dw --with-down --dual "$FIXTURE" activation.json
python -m benchmarks.sparse_dual_pack "$FIXTURE" experts.json
for control in separate power2; do
  python -m benchmarks.sparse_speed --checkpoint "$CHECKPOINT" \
    --arms compact compact --outer-scales hybrid hybrid --attention mxfp8 \
    --qkv vector vector --warp-norm 1 1 --check-replays --repeats 10 \
    --swiglu-pack "$control" power2_mxfp8 --output "step-$control.json"
done
```
