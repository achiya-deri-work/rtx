# Fused NVFP4 SwiGLU and extended hybrid validation

20 December 2026 · [Measurements and learning curves](sparse_swiglu.json.gz) · [Hybrid recipe](sparse_outer_training.md) · [Original profile](sparse_moe_profile.md)

For direct MXFP8 packing of the down weight-gradient operand, see the
[dual packing measurements](sparse_dual_pack.md). To drop the saved BF16
product and rebuild it inside the derivative kernel, see the
[SwiGLU recomputation study](sparse_sequence_followup.md#recomputing-the-swiglu-product-in-expert-backward).

## What changed

The static sparse trainer supports `--swiglu-pack power2` and
`--swiglu-pack exact` for H256 NVFP4 SwiGLU. Both work with current and
hybrid scaling of the gate input and expert weights. The default remains
`separate`. SiTU and other widths retain the original implementation.

Each warp reads a whole routed row of gate and up values. Each lane
computes eight SwiGLU values in FP32. The kernel rounds to BF16 once,
saves that product for the existing MXFP8 backward and uses those same
rounded values for quantization. A warp maximum supplies one outer scale
per row. Pairs of lanes share a block maximum across 16 values. The
kernel writes E2M1 data, MMA-layout E4M3 scales and one FP32 product of
activation and weight scales per row. The grouped ping-pong GEMM applies
that last factor to FP32 accumulators after the complete reduction and
before its BF16 store. Routing weights are still applied after FC2.

This removes a logical reread of 30,720 × 256 BF16 values per layer,
15 MiB or 120 MiB across eight layers. The down weight pack remains a
separate launch. Row factors introduce 120 KiB per layer, plus epilogue
loads. These counts describe tensor traffic and do not measure DRAM
bandwidth. The model still saves the BF16 product. The schedule uses
four warps per CTA and a full 128-row physical tile, including padding.

Power-of-two uses the next power of two at or above row AMAX / 2688.
Exact uses row AMAX / 2688 directly. Both give zero rows a factor of one.
Each changes the activation scaling domain from the full grouped product
to a single routed row. Neither policy is selected automatically.

## Three matched hybrid pairs

Each run used the same 302,625,040-parameter encoder with MXFP8 attention,
NVFP4 expert forward, MXFP8 backward, compact AdamW and 15 × 512 input
bytes per step. For seeds 841–843, GPU 0 ran the original and hybrid
policies with separate SwiGLU packing from a frozen P0 source copy.
Each run trained for 2,048 updates or 15,728,640 input bytes. The
initialization, masks, validation data, learning rate schedule and training
stream matched within each pair. The independent holdout includes 420
documents and 32,351 masked targets per model.

| Seed | Validation current | Validation hybrid | Holdout current | Holdout hybrid |
|---:|---:|---:|---:|---:|
| 841 | 1.35221 | 1.34926 | 1.06139 | 1.05344 |
| 842 | 1.35079 | 1.34857 | 1.07243 | 1.06983 |
| 843 | 1.35269 | 1.36341 | 1.07918 | 1.07842 |
| Mean | 1.35190 | 1.35375 | 1.07100 | 1.06723 |

Scores are bits per masked target, lower is better. Mean native holdout
accuracy was 78.26% current and 78.22% hybrid. With a common BF16 expert
evaluation, mean holdout bits were 1.06953 current and 1.06802 hybrid.
Each hybrid run recorded zero upper-range violations. No normalized block
in the periodic first-pool probes fell below the scale floor. The results
support using hybrid in further tests. Three seeds at this horizon
cannot establish equivalence or long-run superiority.

## Fused packing

The 2,048-step hybrid plus power2 run used GPU 1, seed 841 and the
same input streams and recipe as the GPU 0 controls. It reached 1.35212
validation bits, 1.05786 native holdout bits (78.36% accuracy) and
1.05706 holdout bits with BF16 experts. This falls between current
and hybrid on the native holdout. Only power2 received a training run.

### Performance

Both comparisons used RTX 5090s and a seed 841 step-12,000 checkpoint.
The full step on GPU 0 used hybrid throughout, D768, 60 experts, top-4
and H256. It includes the training graph and optimizer at zero learning
rate. Compilation, data preparation and evaluation are excluded. GPU 1
measured SwiGLU through the down projection on a fixed fourth-block
input with no gradients. Each pair used ABBABAAB / BAABABBA / BAABABBA /
ABBABAAB with four-second gaps. Each arm has 16 samples averaging
10 steps or 128 projection replays. Speedups use the median paired group
ratio. Percentiles apply to sample means.

| Scope | Packing | Median | p95 | p99 | Paired speedup |
|---|---|---:|---:|---:|---:|
| Step (ms) | Separate | 22.320 | 22.331 | 22.341 | 1× |
| Step (ms) | Row power2 | 22.260 | 22.266 | 22.267 | 1.0026× |
| Projection (µs) | Separate | 67.307 | 68.920 | 69.320 | 1× |
| Projection (µs) | Row power2 | 67.007 | 69.787 | 73.677 | 1.0078× |
| Projection (µs) | Separate | 67.867 | 69.850 | 70.243 | 1× |
| Projection (µs) | Row exact | 68.227 | 71.860 | 75.330 | 0.9905× |

All four complete-step groups favored power2, but the gain was within
the study's 2% tolerance. On the projection fixture, power2 matched the
original output bit for bit. Exact changed it by 3.50% relative L2.
Relative to the FP32 projection of the saved product, errors were
7.90% for separate and power2, 7.82% for exact.

### Gradient check

Across eight frozen training windows the median relative L2 difference
in full-model gradients was **11.47%** between separate and power2.
Repeating each graph gave 0.74% and 0.72% respectively. The largest
absolute loss difference between policies was 0.00157.

On those eight windows, the layer check propagates the baseline between
blocks, so each comparison starts with the same inputs. All 64 checks
matched eager BF16 SwiGLU exactly and matched an independent row-scale
reference using the original grouped GEMM. Against the original
tensor-wide scale, the largest relative projection differences in
layers 1–3 were 8.75e-6, 3.40e-5 and 2.02e-6. Layers 4–8 matched
exactly. Small projection differences could affect later discrete
routing decisions. The contribution of routing to the gradient change
has not been isolated.

Keep separate packing as the default. The small timing gain and single
training seed do not justify accepting the gradient change by default.

## Reproduce

Run from the checkout with the study's full FineWeb corpus. Use an empty
output directory for each arm. For each seed, run current and hybrid
with separate packing. For seed 841, also run hybrid with power2.
The training and evaluation commands are

```bash
export CUTE_DSL_USE_EXTENSION_COMPILER=1 TORCHINDUCTOR_COMPILE_THREADS=1
python -m benchmarks.train_sparse_mlm "$RUN" swiglu --attention mxfp8 \
  --execution compact --outer-scales "$POLICY" --swiglu-pack "$PACK" \
  --steps 2048 --seed "$SEED" --log-every 64 --eval-every 512 \
  --val-batches 32 --save-every 2048
python -m benchmarks.eval_sparse_mlm "$RUN" --arm swiglu
```

For timing, use the seed 841 step-12000 SwiGLU checkpoint and the
[fourth-block fixture](sparse_moe_profile.md) from that checkpoint.

```bash
python -m benchmarks.sparse_swiglu "$FIXTURE" down.json
python -m benchmarks.check_sparse_swiglu --checkpoint "$CHECKPOINT" --output layers.json
python -m benchmarks.sparse_speed --checkpoint "$CHECKPOINT" \
  --arms compact compact --attention mxfp8 --outer-scales hybrid hybrid \
  --swiglu-pack separate power2 --check-replays --repeats 10 --output full.json
```

The archive contains full-step and projection timing groups, gradients
summarized by relative error, learning curves, configuration fingerprints
and per-pool scores. It excludes the training windows and checkpoint tensors.
