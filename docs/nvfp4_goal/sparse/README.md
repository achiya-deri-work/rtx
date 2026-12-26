# Sparse SiTU precision pilot

[Interactive paired curves](index.html) · [All 24 runs](matched.csv) ·
[Seed dispersion and one-sided bounds](summary.csv) · [Interactions](interactions.csv)

**The expert switch accounts for most of the speed gain.** At equal training
tokens the full NVFP4 recipe averaged 9.2% higher throughput with AdamW and
6.5% higher with Muon. Both saved about 0.60 GiB. AdamW's mean held-out
loss changed little. With Muon, both substitutions cost accuracy. Muon
still achieved the best absolute loss and accuracy under each precision.

| Optimizer | NVFP4 layers | Loss | Gap | BF16 gap | Accuracy % | k tokens/s | Peak GiB |
|---|---|---:|---:|---:|---:|---:|---:|
| AdamW | None | 1.01131 | — | — | 69.187 | 395.9 | 3.54 |
| AdamW | QKV and O | 1.01594 | +0.00463 | +0.00302 | 69.098 | 404.9 | 3.36 |
| AdamW | Shared and routed SiTU | 1.01067 | −0.00065 | −0.00112 | 69.242 | 422.7 | 3.13 |
| AdamW | Both | 1.01170 | +0.00039 | −0.00141 | 69.314 | 432.3 | 2.94 |
| Muon | None | 0.90321 | — | — | 72.267 | 293.2 | 3.24 |
| Muon | QKV and O | 0.91152 | +0.00831 | +0.00689 | 72.093 | 298.0 | 3.06 |
| Muon | Shared and routed SiTU | 0.91286 | +0.00964 | +0.00757 | 72.067 | 307.2 | 2.82 |
| Muon | Both | 0.92098 | +0.01777 | +0.01422 | 71.847 | 312.4 | 2.63 |

Loss gaps are changes from the MXFP8 control for the same optimizer, in
nats per held-out byte. The BF16 column switches both readouts to BF16.
With Muon, both individual changes increased native loss on every seed.
The mean interaction was −0.00018 nats, close to additive. About 80% of
the joint gap remained on common readout. No final held-out projection
input exceeded 7.8125 in absolute value across the 24 runs, below the first
fixed-scale limit of 14. These probes cannot rule out training-time spikes.

The joint AdamW gap varies from −0.00182 to +0.00272. The exploratory
one-sided 95% paired bounds are +0.00422 nats for loss and −0.215 points
for accuracy. The Muon bounds are +0.02251 and −0.619 points. These are
three-seed Student bounds with no multiple comparison correction.
The experiment estimates variability for future tests.

The MXFP8 and full NVFP4 arms clipped on 99.4% and 98.2% of Muon steps,
versus 10.9% and 11.3% with AdamW. The next comparison should vary the
shared gradient clip threshold in both precision arms before attributing
the deficit to a particular NVFP4 estimator.

## Design

Six D768 layers, 32 routed H128 experts with top four and one shared H768.
Use a single 8192-token pool and causal attention. The balancing pool can
couple predictions across positions so use this as a training comparison only.
Run 600 steps on each of seeds 711, 712 and 713 with both AdamW and Muon.
Compare genuine MXFP8 with NVFP4 in QKV, O, shared and routed SiTU.
Measure paired native loss and accuracy at the same token count and repeat
readout in common BF16. Check for divergence, dispersion and clipping.
This first sparse pilot estimates variability. It cannot establish parity.

Two crossed runs per seed and optimizer isolate the contribution of QKV and O
together from the contribution of the routed and shared SiTU layers together.
All four cells keep the attention core, router arithmetic, output head and
optimizer recipe fixed. Estimate the interaction as the joint change minus
the sum of the two changes in isolation. Treat it as descriptive at three seeds.

## Reproduction

Run on SM120 with the same TinyStories byte cache. For the study GPU 0 ran
AdamW in the order below. GPU 1 ran Muon in the order both, control, experts,
projections. Keep precision comparisons on the same board.

```bash
out=$(mktemp -d)
for opt in "" --muon; do
    python -m benchmarks.train_eden_projection "$out" mx --stack --sparse $opt
    python -m benchmarks.train_eden_projection "$out" fixed --stack --sparse $opt
    python -m benchmarks.train_eden_projection "$out" fixed --mlp-precision mx --stack --sparse $opt
    python -m benchmarks.train_eden_projection "$out" mx --mlp-precision fixed --stack --sparse $opt
done
python -m benchmarks.report_eden_sparse "$out"
python -m benchmarks.plot_eden_sparse "$out"
for opt in "" muon/; do
    for arm in mx fixed; do
        base="$out/sparse/$opt"
        python -m benchmarks.profile_eden_sparse "${base}${arm}-711.json" "${base}profile-${arm}.json"
    done
done
```

The model has 81,920,268 trainable parameters. Four 128-channel experts plus
the shared 768-channel expert give 1,280 active SiTU channels per token.
Each routed expert gets exactly 1,024 slots. The router uses FP32 affinity
arithmetic, Sinkhorn and balanced assignment with a nonzero random projection.
The expert weights and router projection use a normal distribution truncated
at two standard deviations with initial standard deviation 0.02. Down matrices
use 0.02 divided by the square root of twice the one-based layer depth.
The tied embedding and head, BF16 attention with RoPE and QK normalization,
RMS prenorm and post-sublayer normalization remain fixed. There is no dropout.

All arms use FP32 masters, global norm clipping at 1, learning rate 0.0003
and weight decay 0.1. AdamW uses betas 0.9 and 0.95. Muon uses Nesterov
momentum 0.95, five Newton–Schulz steps and Torch's AdamW RMS matching.
Muon updates the individual Q, K, V and O matrices plus each shared and
routed gate, up and down independently. Batched products process the expert
banks. AdamW handles the router, norms and tied vocabulary matrix.

The `mode` field in raw results denotes the base module. Read `projections`
and `mlp` for the actual precision. MXFP8 uses saved BF16 preactivations.
NVFP4 uses 4/6 packing, RHT16 and stochastic MS-EDEN. The fixed outer factors
apply to attention projections only. The routed SiTU arm uses dynamic 16×16
square weight tiles and a hidden-space route gradient. The shared SiTU arm uses
dynamic row factors. The NVFP4 projection schedule is the original K128 study
schedule for continuity with the dense pilot. Adding the compact O schedule
is an independent throughput experiment.

Each seed uses 4,915,200 targets from the beginning of the stream, with 131,072
held-out targets from the end. Every 100 updates, score the current model
in its own arithmetic and in BF16 with identical weights. Common readout
recomputes routes from the resulting hidden states. It measures the
quality of the trained weights under a common evaluation policy.
The two mixed cells isolate substitutions of complete recipes. They do
not separate quantization from schedule, routing-gradient estimator or
stochastic draw ordering. Precision changes can alter discrete routes.

Peak memory is allocated training memory over steps 101–600. Throughput is
the median over those five 100-step windows per run, averaged across seeds.
It includes optimizer work and excludes compilation and validation. Whole
runs were sequential within each board. These timings provide model context
for the separate interleaved [layer speed tests](../README.md).

## CuTe compilation regression

The first full NVFP4 runs repeatedly compiled the same preparation kernels.
The 16-entry Python factory discarded plans as the decoder moved among
projections, shared layers and routed layers. The larger compiled-kernel
cache previously keyed these objects by identity. Recreating the same plan
could trigger a fresh compilation. Interrupting the stalled backward pass
located the miss in SiTU preparation at the CuTe launch cache.

Preparation operators now compare the twelve original constructor arguments,
including mode suffixes before normalization. This preserves the compiler
specialization across factory eviction and also works for nested partner
packs. The cache sizes and arithmetic are unchanged. The two restarted
runs reproduced both initial validation readouts. The initial attempts
never reached the first 100-step evaluation and are excluded from timing.
See [cache eviction and optimizer tests](../../../tests/test_eden_sparse.py).

## Measurement environment

HOME RTX 5090s (SM120), Torch 2.15.0+cu132 and CuTe DSL 4.9. Local worktree
based on a54288e. The source digests accompany the results. The model runs
16 sequences of 512 bytes per update. The training callable uses fullgraph,
static TorchInductor with CUDA graphs disabled. Optimizer and evaluation
run eagerly. Activations, stored matrix weights and their gradients are
BF16. FP32 handles master weights and optimizer states, scalar router
parameters, reductions, routing arithmetic, normalization statistics, RoPE,
logits and loss. The Muon orthogonalization uses BF16 matrix operands.
BF16 reduced-precision reduction is disabled. These experimental kernels
use NVFP4 backward as well as forward. The production NVFP4 linear recipe
with MXFP8 backward is outside this comparison.

## Phase profile

CUDA event intervals on GPU 0 across 100 updates after 10 warmups with seed
711. Each profile checks the reference initialization and training data
digests. AdamW then Muon ran in the same process for each precision using
`--also`. This replay holds hardware fixed across optimizers. Intervals
include any gaps on the stream, including host launch delays. The total
also includes master gradient conversion, clipping and copying updated
weights. Medians of individual phases need not sum to the median update.

| Optimizer | Run | Forward ms | Backward ms | Optimizer ms | Update p50 / p95 / p99 ms |
|---|---|---:|---:|---:|---:|
| AdamW | [MX](profile-mx.json) | 7.331 | 10.596 | 1.517 | 20.763 / 20.967 / 21.030 |
| AdamW | [NV](profile-fixed.json) | 6.646 | 9.580 | 1.517 | 19.054 / 19.191 / 19.258 |
| Muon | [MX](muon/profile-mx.json) | 7.612 | 10.800 | 9.928 | 29.739 / 29.886 / 29.905 |
| Muon | [NV](muon/profile-fixed.json) | 6.871 | 9.892 | 9.938 | 28.082 / 28.201 / 28.258 |

The NVFP4 runs each recorded 1,800 Python preparation-cache misses but
zero misses in 19,800 lookups of the shared CuTe launch cache after warmup.
That counter covers the monitored launcher only. The matched full-model
forward and backward speedups are around 1.10×. These numbers include
routing, attention, normalization and the head. They do not establish
the component-level 1.35× targets.
