# Packed attention and saved activations on two RTX 5090s

19 December 2026 · Torch 2.14.1+cu132 · CuTe DSL 4.7.0 · working tree based on `9ecfce2`

The clearest improvement in a training call was **4.5–5.4% less time for
packed image attention**. Grouping scale writes also made several standalone
kernels considerably faster. The complete MLP and expert calls remained
within a 2% tolerance.

[Raw timings, controls, schedules, source hashes and checks](cute_scale_groups.json.gz)
· [Previous CuTe implementation](cute_gain_cost.md)

## Attention with K correction

The left comparison keeps K correction on and changes only how backward
loads the softmax maximum, reciprocal and output gradient dot product.
The right comparison uses the new schedule for both arms and turns K
correction on. Each comparison uses separate graph captures.

| Bidi workload | Prior → new µs | Change | Plain → K fit µs | K fit cost |
|---|---:|---:|---:|---:|
| 16 packed images, MHA64 | 413.7 → 395.0 | −4.51% | 385.7 → 391.8 | +1.56% |
| 16 packed images, MHA128 | 831.7 → 786.8 | −5.41% | 768.7 → 785.6 | +2.17% |
| 32 × 512, MHA64 | 342.5 → 339.4 | −0.91% | 333.3 → 340.7 | +2.18% |
| 4 × 4096, MHA64 | 1587.6 → 1560.5 | −1.78% | 1531.5 → 1556.2 | +1.37% |

These are private CuTe training graphs with BF16 inputs, RMSNorm, RoPE,
query scales, MXFP8 packing, attention, dO preparation, backward and inverse
prologue. Projection GEMMs and optimizer steps are excluded. All have
eight heads. The image pack repeats 196, 256, 400, 576, 784, 1024, 1296
and 1600 tokens twice. Both long comparisons flagged timing variation.

The new backward issues FP32 loads before waiting on the staged Q and dO.
Ragged tiles distribute the statistics with warp shuffles. Aligned full
D64 tiles load pairs. Full D128 tiles keep the old schedule because early
pair loads slowed the long sequence screen. Plans 29 and 30 are private
backward candidates for bidirectional MHA64 and MHA128. Plans 8 and 9
retain the direct path. Public attention dispatch is unchanged.

The largest relative L2 difference among outputs and gradients was 0.0027%
versus the prior schedule. Against Triton with the same K correction it
was 0.068%. These comparisons use synthetic inputs. They do not measure
training convergence or the accuracy benefit of K correction.

## Saved activations

Each block of 32 tokens still gets its own scale. A CTA now exchanges up to
four tiles with one barrier and writes neighboring scale bytes together.
The physical stride determines whether a one-, two- or four-byte store is
legal. The expert derivative caps the group at two since it exchanges
three operands. The changes require no new global scratch.

| Isolated operation | Triton µs | New CuTe µs | Latency change |
|---|---:|---:|---:|
| Dense dW reblock, row-major | 41.12 | 28.72 | −30.13% |
| Dense dW reblock, MMA128 | 32.78 | 28.70 | −12.33% |
| Expert reblock | 16.50 | 12.29 | −25.31% |
| Routed dY and X preparation | 178.11 | 150.48 | −15.51% |
| Indexed preparation | 113.53 | 96.32 | −14.99% |
| Expert derivative, MXFP8 gate/up | 84.05 | 84.56 | +0.62% |

All six comparisons reproduced the written payloads and scales byte for
byte. The indexed path omits X. Every microbenchmark flagged timing
variation. All four groups agreed on the direction in the first five rows.
The derivative changed direction between groups. At 36 × 2816 × 128,
each element requires a BF16 dH read, three MXFP8 reads and five MXFP8
writes, plus scales. That is about 133 MB of logical traffic per call,
or 1.57 TB/s at 84.56 µs. Actual DRAM traffic depends on cache residency.

The dense microbenchmark used 16,384 tokens, H1536 and output width 768.
The routed screen used D512 and 36 experts of width 128 with top-6 routing,
rounding capacity to 128. A separate screen without gaps compared the
previous CuTe implementation to this one. Row-major reblocking fell from
45.16 to 29.20 µs and indexed preparation from 118.52 to 95.80 µs.
The aligned SiLU path now reads four elements per lane. At 4096 tokens
and H1536, packing fell from 17.68 to 10.24 µs and the BF16 derivative
from 16.41 to 10.47 µs. At 16,384 tokens the respective savings were
only 3.7 and 3.6 µs. Every prior CuTe byte comparison passed.

### Whole-layer checks

| Captured training call | Triton helpers → CuTe µs | Change | Previous CuTe → new µs | Change |
|---|---:|---:|---:|---:|
| MLP, saved MXFP8, overlapping dW | 1328.0 → 1336.5 | +0.66% | 1328.4 → 1335.8 | +0.51% |
| Routed MoE, MXFP8 gate/up | 2064.9 → 2041.3 | −1.12% | 2073.1 → 2039.3 | −1.61% |
| Routed MoE, BF16 gate/up | 1992.7 → 1980.7 | −0.62% | | |

Both layers used 16,384 tokens and width 512. The MLP used H1536 and
prequantized projections. Both arms verified dispatch to the intended
reblock implementation. Starting dW earlier helped the 16K screen by
about 1% and hurt the 4K screen by about 3%, so stream order is unchanged.
The routed case used fixed balanced routes, 36 × H128, top-6 and capacity
rounded to 32. It excludes routing decisions, shared experts and optimizer
work. All returned outputs and gradients matched exactly except for BF16
gate/up against Triton, with maximum relative L2 difference 0.000232%.
The prior CuTe BF16 derivative already differed slightly from Triton.

### Protocol and validation

Each comparison ran on a single idle HOME RTX 5090. Captured graphs ran
in four groups of `ABBABAAB`, `BAABABBA`, `BAABABBA`, `ABBABAAB` with
four seconds between groups. There were 16 samples per arm, with 12
replays per sample for attention and standalone kernels, eight for
layers. Tables show arm medians and median group latency ratios. The
separate screens without gaps are diagnostics. They use ten replays
per sample for individual saved-state helpers.

To measure backward prefetch or K fit directly on the same QKV storage,
run the two comparisons separately. The CLI summarizes individual paired
ratios, so its estimator differs slightly from the tables above.
The CLI repeat measured 413.9 → 395.1 µs for packed MHA64, or 1.047×.

```bash
python -m benchmarks.study_cute_panels /tmp/stats.json --case images --width 64 --compare stats
python -m benchmarks.study_cute_panels /tmp/gain.json --case images --width 64 --compare gain
```

The tests cover full and ragged tiles, empty sequences, misaligned views,
fused-tail fallback, byte checks for one, two and four scale groups,
compiled execution and saved-state gradients. Focused Compute Sanitizer
runs completed with zero memory errors, race hazards or synchronization
errors.
