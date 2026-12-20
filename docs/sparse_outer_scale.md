# NVFP4 outer scaling on the 303M sparse encoder

20 December 2026 · [Replay records](sparse_outer_scale.json.gz) · [Baseline](sparse_speed.md)

## Question

How much can we save by removing outer reductions from the two expert GEMMs?
The benchmark keeps the native AMAX quantizer, E2M1 values, per-16 E4M3
scales, BF16 intermediate storage and MXFP8 backward. The study trainer
already computes BF16 weight peaks during AdamW writeback and packs the
normalized inputs before top-four duplication. The baseline reduces the
weight peak buffers and computes current activation scales in forward.

Each factor is a decode scale. In the [quantizer](../rtx/kernels/nvfp4_quant.py)
the inner scale is the nearest E4M3 value to the block maximum divided
by six times the outer scale, clamped to [1/64, 448]. For outer scale G,
the unclamped block maximum interval is [6G/64, 2688G]. Scaling G by
a power of two preserves the effective block grid within that interval,
assuming equivalent arithmetic. It can change small blocks at the floor
and large blocks at the ceiling.

## Timing

RTX 5090 GPU 1, Torch 2.15.0+cu132, CuTe DSL 4.9. Fixed fourth-block
fixture from the seed 841 step-12000 checkpoint, 7,680 tokens, D768,
60 H256 experts, top four. Both arms replay fullgraph-compiled CUDA
graphs with the same BF16 parameters, inputs, routing and upstream gradient.
Includes packing and combine, excludes attention, routing, optimizer and
any cost for maintaining or checking the trial scales. The no-grad and
training graphs are separate. Each pair has four interleaved groups,
four seconds apart, 16 samples per arm and 64 replays per sample.
Use the median within-group ratio for speedup. Pooled latency medians
can give a slightly different ratio.

| Change | Scope | Current µs | Candidate µs | Speedup |
|---|---|---:|---:|---:|
| Fixed X | Forward | 160.5 | 154.4 | 1.036× |
| Fixed X | Forward + backward | 638.9 | 626.3 | 1.020× |
| Fixed X and W | Forward | 160.1 | 146.2 | 1.094× |
| Fixed X and W | Forward + backward | 639.5 | 623.3 | 1.026× |

Fixed X alone showed forward sample variation and its training result
fell within the 2% tolerance. The combined recipe passed both checks
for timing consistency. Both recipes keep current SwiGLU scaling.

All six checks passed for each timed alternative on the fixed fixture.
These compare no-grad output, training output, input gradient, both
expert weight gradients and route-weight gradient via `torch.equal`.
The trial uses constant factors supplied as device tensors. X denotes
the normalized activation with G = 1/32. W denotes both weight banks
with G = 1/1024. The other trials in the archive supply the frozen
SwiGLU product scale (xp) or that scale and both exact frozen weight
scales (all). These two are diagnostic comparisons with already known
values. The forward-only xp comparison changed direction between groups.
The all comparison has order sensitivity. No full training speedup is measured.

## Range replay

Frozen step-12000 checkpoints from seeds 841–843. For each, the last
16 training windows and masks were regenerated using the original recipe
at fixed final weights. We ran all eight blocks in sequence with the
study's BF16 SDPA attention. Each candidate used the same inputs, routes
and preactivations, with the original output propagated to the next block.
The sample includes 384 layer calls and 192 with eight prior observations.
It does not cover initialization, optimizer drift or the MXFP8 attention path.

Fixed X alone and fixed X with W both matched all 384 gate/up outputs.
Using the fixed down weight factor with current product scaling also
matched all 384 down outputs. These are native projection checks.
The timing fixture is the only backward comparison.

The largest measured RMSNorm affine magnitude was 1.3581. At D768 the
analytical bound before BF16 rounding is about 37.64, compared with the
candidate ceiling of 84. The smallest normalized block maximum was 0.0762,
well above the candidate floor of 0.00293. The largest expert weight
magnitude was 0.34961 and the smallest weight block maximum was 0.00693.
The candidate weight interval is [0.00009155, 2.625]. These observed margins
are specific to the checkpoints. A production implementation should
monitor the weight block range at writeback and check the RMSNorm affine
bound. Small normalized blocks can still hit the floor even with a bound
on the maximum.

SwiGLU block maxima ranged from 0.000954 to 492. The current tensor-wide
power-of-two scaling put 235,545 of 188,743,680 blocks below the normal
scale floor. Layers one and two accounted for 234,736 of them. Counted
before rounding, this measures exposure to the clamp. The effect on a
particular projected output depends on the weights and surrounding terms.

| Alternative for the down input | Changed projection calls | Calls above ceiling | Worst relative output L2 vs current |
|---|---:|---:|---:|
| Fixed 1/4 | 161/384 | 0 | 0.02459% |
| Fixed 1/2 | 194/384 | 0 | 0.04788% |
| Fixed 1 | 231/384 | 0 | 0.08651% |
| Fixed 2 | 307/384 | 0 | 0.15893% |
| Max of previous eight power-of-two scales | 24/192 | 2 | 0.01148% |
| Twice the previous maximum | 92/192 | 0 | 0.02459% |
| Power-of-two per routed row, simulated | 139/384 | 0 | 0.01340% |

These differences measure departure from the existing NVFP4 projection.
An accuracy claim needs a higher-precision reference and matched learning.
Row scaling was simulated by dividing BF16 inputs by each row factor,
calling the native grouped GEMM with unit activation factor, then restoring
the row factor on output. No runtime inference should be drawn from that
simulation. The history is local to each layer and seed, computed from
preceding windows at one checkpoint.

## Engineering priorities

1. Keep current product scaling initially. Move final weight factor
   preparation to the update boundary and derive the input factor from
   RMSNorm affine weights. Compare guarded fixed factors against fresh
   factors computed outside forward. Include update costs and first use.
2. For H256, test a warp per routed row producing SwiGLU, its BF16 saved
   product, E2M1 payload and MMA-layout E4M3 scales. Compare a power-of-two
   row factor against an exact row factor. Charge the rowwise GEMM epilogue,
   saved state, weight packing and upstream layout conversions. Keep
   route weighting after the projection.
3. Compare against packing weights during optimizer writeback. Holding
   all FP4 expert weights plus block scales takes 151.875 MiB more if
   added alongside BF16. Count the cost of updating and reading the
   packed bank. Validate whole-step speed and memory on the laptop.

[Composer 2](https://cursor.com/resources/Composer2.pdf) motivates
per-token activation scales with MXFP8 backward.
[miniTE](https://www.lmsys.org/images/blog/minite/report.html) provides
a producer-fusion precedent. Its router weighting precedes FC2.
RTX combines the expert results after FC2.

## Archive fields

Each layer entry has seed, zero-based batch, one-based layer and maximum
absolute affine weight. Operand arrays x, gu, p and down give the smallest
block maximum, largest block maximum, current decode factor and count
below the floor. Frozen weights are recorded on the first window.
Fixed-gate flags cover X alone and X with W. The fixed_w flag checks
the down projection. Trial arrays give factor, changed element count and
relative output L2. The local trial omits the factor because it is a vector.
Timing records contain the original paired groups and variation flags.
The archive contains metrics only, with no weights or activation tensors.
