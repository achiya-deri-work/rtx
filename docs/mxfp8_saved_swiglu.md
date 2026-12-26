# Saving gate and up for dense MXFP8 SwiGLU

The experimental training function keeps the exact MXFP8 gated product for
the down weight gradient and saves both preactivations in the forward GEMM
epilogue. Backward skips the gate/up GEMM that normally reconstructs them.
Standard `rtx.mxfp8_mlp` and `rtx.MXFP8MLP` defaults stay unchanged.

```python
from rtx.autotune.saved_swiglu import tune_saved_swiglu
from rtx.experimental_mxfp8_glu import saved_swiglu

state = "bf16"  # or "mxfp8" for less retained memory
plan = tune_saved_swiglu(x, gate_up_weight, down_weight, state=state).config
y = saved_swiglu(x, gate_up_weight, down_weight, state=state, schedule=plan)
```

Tune before compilation or graph capture. The tuner times complete forward
and backward pairs with the storage format fixed. Each candidate must match
the reference schedule for its own format in eager execution and graph replay.
Omitting the schedule selects a 128×64 gate tile and a separate derivative.

Use contiguous, 16-byte aligned BF16 tensors on SM120. X flattens to [M,K],
weights are [2H,K] in gate then up order and [O,H]. M must be at least 2048,
K/H/O at least 256, all divisible by 128 with 32-bit indexing. First-order
training only. The backward computes all three gradients even when only one
is requested. No norm, bias, activation selection or inference optimization.

## What changes

The product uses the original accumulators. The retained gate and up each
round to BF16. The compressed path then packs them independently into E4M3
with one E8M0 scale per 32 features. Both backward variants round dHidden to
BF16 and pack dGate and dUp independently for the input and weight gradients.
The fused schedule reuses the down dX GEMM's shared memory after the last
input stage, avoiding the global BF16 dHidden write and read.

| Retained data beyond input and weights | Bytes per M×H element |
|---|---:|
| Recompute | 0 |
| Existing saved MXFP8 product | 1.03125 |
| Product and BF16 gate/up | 5.03125 |
| Product and MXFP8 gate/up | 3.09375 |

Compression saves 38.5% of the new retained state. Product-only storage
is still smaller. Layer peak allocation also depends on temporary buffers
and the selected GEMM schedules. Saved activations accumulate across layers.

## RTX 5090 measurements

[Raw samples and schedules](mxfp8_saved_swiglu/paired.json) use Torch
2.15.0+cu132, O=K, seed 713, eight trials per shape and arm. The existing
recompute and product-only paths used balanced search with their training
default as incumbent. The two new arms searched four forward tile choices
and two backward schedules. This is a trial-count comparison. Compilation
and tuning time are excluded.

Fullgraph training used separate CUDA graphs for forward and backward.
Each sample averages eight consecutive pairs. Each comparison uses
ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps between
groups and rotated comparison order within each group. Speedups divide
paired control and candidate medians. F and B are microseconds from
the recomputation comparison. The last column uses a separate direct pair.

| M × K × H | Gate/up | F | B | B vs recompute | F+B vs recompute | F+B vs product only |
|---|---|---:|---:|---:|---:|---:|
| 4096 × 512 × 1280 | BF16 | 75.8 | 135.5 | 1.506× | 1.207× | 1.012× |
| | MXFP8 | 80.6 | 136.5 | 1.494× | 1.173× | 0.988× |
| 8192 × 1024 × 2560 | BF16 | 436.0 | 829.0 | 1.548× | 1.236× | 1.025× |
| | MXFP8 | 460.7 | 812.5 | 1.579× | 1.227× | 1.022× |
| 4096 × 2048 × 3072 | BF16 | 467.0 | 942.9 | 1.372× | 1.252× | 1.131× |
| | MXFP8 | 477.0 | 936.7 | 1.378× | 1.245× | 1.130× |

BF16 saves beat product-only in all four groups per shape. At width 512,
the cost of writing preactivations nearly offsets the faster backward.
With the same BF16 gate tile, fusing the derivative changed F+B speed by
+0.24%, −0.54% and −0.40% in table order. Its main benefit is eliminating
one M×H BF16 temporary. The tuner chose fusion only for BF16 at width 512.

| M × K × H | Recompute | Product only | BF16 separate | BF16 fused | MXFP8 separate |
|---|---:|---:|---:|---:|---:|
| 4096 × 512 × 1280 | 130.5 | 108.8 | 99.3 | 89.3 | 89.6 |
| 8192 × 1024 × 2560 | 517.3 | 435.2 | 323.5 | 283.5 | 285.0 |
| 4096 × 2048 × 3072 | 245.2 | 593.6 | 257.6 | 233.6 | 234.3 |

Peak allocated MiB for a single warmed compiled layer includes resident
runner buffers, outputs and gradients. It excludes inputs, parameters and
graph capture pools. Different tuned schedules have different workspaces.

Forward outputs matched recomputation exactly. Relative L2 errors in dX and
dGateUp were 1.19–1.22% with BF16 and 4.67–4.77% with MXFP8. Down weight
gradient differences were at most 0.0077% across tuned schedules. Both
formats keep the same product bytes. The independent fixed-schedule
derivative test checks the down gradient exactly.

```bash
python -m benchmarks.compare_saved_swiglu /tmp/swiglu.json --plans /tmp/swiglu-plans
```

Use a fresh plans directory for a different GPU or software build.

## Matched training check

[All nine logs and initialization and data hashes](mxfp8_saved_swiglu/training.json)
cover seeds 711–713. Each run trained a six-layer 18.23M byte decoder on
TinyStories for 600 AdamW steps of 8 × 512 targets (2,457,600 targets).
All arms used SwiGLU, identical initial parameters within seed, identical
token windows and the same disjoint 65,536 validation targets. Initial
native losses matched exactly within each seed. Training used the static
default schedules, including separate backward for both new arms.

| Method | Validation loss, mean ± sample SD | Byte accuracy | Common BF16 MLP loss | Last 100 steps train loss |
|---|---:|---:|---:|---:|
| MXFP8 recompute | 1.09703 ± 0.01141 | 66.550% | 1.09692 | 1.09116 |
| BF16 gate/up | 1.09387 ± 0.00803 | 66.567% | 1.09371 | 1.09213 |
| MXFP8 gate/up | 1.09402 ± 0.00735 | 66.626% | 1.09391 | 1.09092 |

Native loss and accuracy use the training MLP. The common check switches
each trained model to the same BF16 SwiGLU for evaluation. Seed 712 accounts
for most of the apparent advantage. Both save formats tracked recomputation
over this short run. Long-run convergence and larger models remain open.

```bash
for mode in swiglu_recompute swiglu_bf16 swiglu_mxfp8; do
    python -m benchmarks.train_dense_situ "$mode" /tmp/swiglu-training --steps 600 --seeds 711 712 713
done
```
