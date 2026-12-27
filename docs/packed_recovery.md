# Packed optimizer and prenorm measurements

[API](packed_training.md) · [Five model shapes](packed_shapes.md) · [RMSNorm saved state](optimizer_prenorm.md) · [Benchmark](../benchmarks/packed_recovery.py) · [Raw samples and tuning records](packed_recovery.json.gz)

## Whole update

The test uses the 330,972,528-parameter bidirectional encoder, D768, eight layers,
12 heads of width 64, 128 experts of gated width 128, top-4, shared width 512,
and 64 × 512 masked byte tokens. Both NVFP4 arms use resident forward and
backward weights, delayed routed expert scales, FP32 optimizer states, RMS
prenorm, QK normalization, split-half FP32 RoPE tables and MXFP8 attention.
The comparison changes the way the inputs and gradients are prepared.

| Optimizer | Block baseline | Combined | Paired throughput | Range over 4 groups | Combined tokens/s |
|---|---:|---:|---:|---:|---:|
| Muon + AdamW, GPU 0 | 68.06 ms | 62.36 ms | 1.090× | 1.090–1.092× | 525k |
| AdamW, GPU 1 | 57.81 ms | 53.69 ms | 1.077× | 1.075–1.079× | 610k |

The baseline clears gradient buffers, clips in place, prepares the routed and
shared inputs separately and compiles each block. The combined arm lets the
captured backward produce fresh gradient buffers, applies global clipping
inside updates, autotunes the shared scatter, packs both QKV input layouts
during normalization and compiles the complete objective. Each captured
gradient buffer then stays at the same address for optimizer replay. Clearing
gradients to None between ordinary eager steps with a captured optimizer
would invalidate its buffer references.

The combined Muon run also changes Q/K/V to head-wise orthogonalization.
This changes learning behavior. The initial cross-entropy changed from
5.653845 to 5.654625 in both comparisons. Packing FP32 normalization results
directly can resolve quantization ties differently from a BF16 intermediate.
These synthetic runs check execution and timing. They do not establish
training convergence. Neither combined result reaches the 98% historical
throughput goal from [the earlier qualification](packed_gram.md). The original
trainer has a different attention and optimizer implementation.

## Individual changes

Measurements include the optimizer. Each row is its own pair. GPU 0 ran the
first five comparisons. GPU 1 ran the last two. All use Muon. The first
two changes are cumulative. Later pairs use both changes. From the rotary
comparison onward the joint input producer is eligible for tuning.

| Change from A to B | A ms | B ms | Paired throughput |
|---|---:|---:|---:|
| Global FP32 clipping in updates and gradient buffer release before capture | 68.02 | 65.87 | 1.032× |
| Matrix to per-head QKV Muon | 65.05 | 63.59 | 1.023× |
| Separate to forced joint expert preparation | 64.05 | 63.93 | 1.006× |
| Staged to fused QKV with BF16 SDPA | 69.97 | 63.40 | 1.104× |
| MXFP8 attention to fused BF16 SDPA path | 63.98 | 63.37 | 1.009× |
| Compile blocks to compile objective | 62.08 | 61.07 | 1.018× |
| Separate to packed QKV prenorm | 61.58 | 61.55 | 1.003× |

The BF16 comparison includes a different attention prologue and backward.
The benchmark adapter interleaves QKV GEMM panels and split-half QK rotation.
Its backward combines inverse RoPE, QK RMSNorm gradients and two-axis NVFP4
encoding. The affine and gain gradients reduce in FP32. This path is limited
to fixed-length bidirectional MHA, head dimension 64 and D512/768/1024.
It leaves public MXFP8 attention dispatch unchanged. The small advantage
over MXFP8 here does not justify a global change.

The tuner tries 8,192-row K256 panels, routed dY stripes and shared down
and gate/up dW tiles of 64×64 and 64×128, respectively. It checks outputs
and gradients with identical random draws before accepting a schedule.
Forward and backward timings for the direct projections are selected
independently. The joint expert path is eligible when a single compatible
shared expert and routed experts can use the same input equalizers. It
retains separate weight scales and keeps separate preparation as the seed.

## Method

Each pair uses a single RTX 5090, Torch 2.15.0+cu132, balanced tuning, the
same seed and tokens, three alternating warmup updates per arm, then
`ABBABAAB`, `BAABABBA`, `BAABABBA`, `ABBABAAB` with four-second gaps.
Timing covers one synchronized update per sample. The latency columns
are medians of 16 samples per arm. Paired throughput is the reciprocal of
the median of the four within-group B/A latency ratios. Those estimators
can differ at sub-percent margins. Each arm advances its own parameters
and stochastic rounding state. Phase samples run separately after timing.
The raw records contain finite endpoint losses, the first block's schedules,
and zero delayed scale repairs during timing.

```bash
python -m benchmarks.packed_recovery /tmp/packed combined base clip+release+head+auto+whole+prenorm
python -m benchmarks.packed_recovery /tmp/packed adam base clip+release+auto+whole+prenorm --optimizer AdamW
```

## Paired MXFP8 and NVFP4 recipes

Both sides use packed prenorm, whole-objective compilation, captured updates,
optimizer clipping, FP32 master weights and moments, and the same MXFP8
attention core. Both Muon sides use head-wise Q/K/V. The MXFP8 model uses
SwiGLU experts. The NVFP4 model uses SiTU experts with delayed scales and
allows shared preparation. Timings compare complete training recipes. They
do not isolate the cost of the numerical format or measure validation quality.

| Optimizer | MXFP8 ms | NVFP4 ms | NVFP4 throughput / MXFP8 | Range over 4 groups |
|---|---:|---:|---:|---:|
| Muon + AdamW | 77.50 | 62.55 | 1.239× | 1.237–1.241× |
| AdamW | 69.79 | 53.68 | 1.299× | 1.292–1.300× |

Only AdamW clears 1.25× in these pairs. In the Muon pair, the separate
phase checks measured 62.98 to 48.04 ms in forward plus backward and
14.62 to 14.54 ms in the optimizer. An almost unchanged optimizer time
reduces the relative gain from a faster model.

```bash
python -m benchmarks.packed_recovery /tmp/packed mx mx+clip+release+head+whole+prenorm clip+release+head+auto+whole+prenorm
python -m benchmarks.packed_recovery /tmp/packed mxadam mx+clip+release+whole+prenorm clip+release+auto+whole+prenorm --optimizer AdamW
```
