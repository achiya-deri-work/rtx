# CuTe compiler and schedule tuning for packed MXFP8 attention

19 December 2026 · two HOME RTX 5090s · CUDA 13.2 · Torch 2.14.1+cu132 · CuTe DSL 4.7.0
· working tree based on `9ecfce2`

[Raw samples, numerical comparisons, compiler settings, tuning decisions, sanitizer results and source hashes](cute_tuning.json.gz)

The [direct K fit comparison](cute_gain_cost.md) supersedes the cross-row
K cost estimate below and includes warp-level gain prefetch.

The private CuTe defaults had lower median latency in 20 of 20 paired
training comparisons against matched Triton. The median speedup across
workloads was **1.174×**. Short causal MHA128 was within the 2% noise band.
Public dispatch and numerical defaults are unchanged.

## Matched attention training

Each pair ran on one GPU. Both arms used the same interleaved BF16 QKV
views, gradient, offsets and correction policy. CUDA graphs included RMSNorm,
compact split-half RoPE, Q scaling, square MXFP8 packing, attention forward,
dO preparation, backward, inverse prologue and parameter gradients.
The measurements exclude JIT, tuning, projection GEMMs and the optimizer.
Both arms use PyTorch to sum the partial affine gradients.

The four groups were `ABBABAAB`, `BAABABBA`, `BAABABBA`, `ABBABAAB`, with
four seconds between groups and 12 graph replays per sample. Each arm had
16 samples. The table gives arm medians in microseconds. Speedup is the
reciprocal of the median CuTe/Triton latency ratio across the four groups.
Every group favored CuTe. The three 4096-token
pairs and short causal MHA128 triggered timing variation flags.

| Pack | Mask | Heads | Fit | Triton µs | CuTe µs | Speedup |
|---|---|---|---|---:|---:|---:|
| 16 images | Bidi | MHA64 | None | 500.7 | 427.4 | 1.171× |
| 16 images | Bidi | MHA64 | K | 527.6 | 437.1 | 1.208× |
| 16 images | Bidi | MHA64 | QK | 584.4 | 448.9 | 1.302× |
| 16 images | Bidi | MHA128 | None | 918.0 | 823.8 | 1.115× |
| 16 images | Bidi | MHA128 | K | 1058.1 | 836.7 | 1.265× |
| 32 × 512 | Bidi | MHA64 | None | 356.9 | 349.2 | 1.024× |
| 32 × 512 | Bidi | MHA64 | K | 371.3 | 353.1 | 1.050× |
| 32 × 512 | Bidi | MHA128 | None | 755.3 | 736.6 | 1.027× |
| 32 × 512 | Bidi | MHA128 | K | 770.8 | 736.0 | 1.047× |
| 4 × 4096 | Bidi | MHA64 | None | 1790.4 | 1526.1 | 1.175× |
| 4 × 4096 | Bidi | MHA64 | K | 1992.7 | 1672.0 | 1.194× |
| 4 × 4096 | Bidi | MHA128 | K | 3902.4 | 2934.7 | 1.328× |
| 32 × 512 | Causal | GQA64 | None | 256.3 | 210.3 | 1.220× |
| 32 × 512 | Causal | GQA128 | None | 567.0 | 484.4 | 1.173× |
| 32 × 512 | Causal | MHA64 | None | 286.3 | 270.2 | 1.060× |
| 32 × 512 | Causal | MHA128 | None | 619.2 | 613.3 | 1.009× |
| 16 × 1024 | Causal | GQA128 | None | 763.0 | 618.4 | 1.235× |
| 16 × 1024 | Causal | MHA64 | None | 380.9 | 348.0 | 1.095× |
| 12 mixed | Causal | GQA64 | K | 679.8 | 553.1 | 1.229× |
| 12 mixed | Causal | GQA128 | K | 1321.5 | 1042.2 | 1.267× |

MHA has 8 query and 8 KV heads. GQA has 8 query and 2 KV heads. The
16-image pack repeats lengths 196, 256, 400, 576, 784, 1024, 1296 and
1600 twice. Each speedup compares the same fit across implementations.
Within CuTe the separate image MHA64 runs put K and QK fits about 2.3%
and 5.0% above plain MXFP8 in latency. Those cross-row differences are
estimates because only the backend comparison was interleaved.

The initial 14 pairs preceded the short causal scheduling work. The six
short and medium causal pairs include it. The archive records source
hashes per pair. A separate 28-case screen included empty sequences,
irregular tails, 8192 tokens, bidirectional GQA and inputs with RoPE
already applied. Speedups ranged from 1.018× to 1.346×. This screen used
five replays per sample without gaps and overlaps the table.

## What changed

- **Forward** loads V fragments just before PV. This shortens register
  lifetimes. The D128 image kernel went from 34 local loads and 35 local
  stores in the disassembly to zero, with a 104-byte stack falling to zero.
- **Backward** can reload transposed K and V from shared memory and share
  dS exponent codes. D128 went from 40 local loads and 48 stores to 3 of
  each, with a 184-byte stack falling to 16 bytes. These are static
  instruction counts from development builds. The paired BF16 conversion
  and 32-bit store use inline PTX. dQ reductions remain FP32.
- **Short causal GQA** assigns a KV tile and its four query heads to one
  block. dK and dV stay in FP32 registers through the head reduction,
  eliminating both global accumulation buffers and casts. The initial
  32 × 512 GQA128 screen was 0.855×. The new default measured 1.173× in
  the spaced comparison. A separate candidate uses paired FP32 atomic
  updates for independent heads.
- **Load balance** changes the order of causal tiles. The longest tiles
  can run first, across the batch or in groups of four sequences.
  Full, tile-aligned packs can skip row predicates on asynchronous loads.
  Under the packed contract, total tokens equal to batch times the upper
  bound proves every sequence fills its slot. Ragged packs keep masking.

## Tuning and reproduction

The private tuner in `rtx/autotune/_cute_panels.py` starts with Triton and
up to five complete CuTe schedules. It spends the remaining budget on
neighbors of the winner. It varies packing order, tile geometry, pipeline
depth, reloads, head grouping, block order and inverse-prologue unrolling.
It also varies CuTe optimization level, PTXAS -O2 or -O3 and selected
register caps. Caps use `--override-directive-values` so that fixed thread
counts do not silently defeat the limit. Arithmetic flags stay fixed.
In one D128 backward stage screen, changing PTXAS from -O3 to -O2 reduced
643.7 µs to 526.5 µs with identical shared reloads. The tuner scores
whole training calls.

The numerical gate checks every output and gradient at relative L2 ≤ 0.5%.
The speed gate requires more than 2% weighted latency savings and more than
1% in each group. Profiles include host length vectors and frequencies.
Only explicit profiles persist winners. Unprofiled calls use live offsets.
Mixed schedules require `allow_mixed=True`. The cache records the concrete
compiler options and schedule indices. Four profiles passed cache replay.

For short causal MHA128, a 16-trial budget selected `Plan(2, 18, 2, 24, 2)`.
It changed the forward block order and inverse-prologue tile size.
Separate spaced checks measured **1.030×** and **1.022×** against Triton
on the two 5090s. The default row above remains 1.009×. The tuned CLI
also measured 1.179× on short causal GQA128.

```bash
python -m benchmarks.study_cute_panels /tmp/images.json --case images --width 64 --mode 1 --compare native
python -m benchmarks.study_cute_panels /tmp/gqa.json --case short --causal --kv 2 --width 128 --mode 0 --compare tuned
python -m pytest -q tests/test_mxfp8_cute.py tests/test_mxfp8_gain.py tests/test_mxfp8_flash_attention.py
```

Modes 0, 1 and 2 select plain MXFP8, K fit and QK fit. The CLI reports
the median of individual paired ratios, so its summary can differ slightly
from the group statistic above. The largest output or gradient relative
L2 difference in the table was 0.1364% versus the same-policy Triton path.
The 60 targeted tests passed, including independent reference checks,
operator checks and full-graph replay. Compute Sanitizer memcheck,
racecheck and synccheck were clean on 11 cases using CUDA 13.2 bindings.
These synthetic tests measure implementation agreement. BF16 accuracy
and training convergence require separate evidence.
