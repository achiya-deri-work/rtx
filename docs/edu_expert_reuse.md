# NVFP4 SiTU expert reuse on packed Edu

On RTX 5090 GPU 1, the standalone shared expert with row-local scaling
ran **1.234× faster in forward and 1.374× faster in backward** than
MXFP8. A separate packed 1B experiment with global scaling and joint
input reuse improved from 236,062 to 241,456 positions/s including the
optimizer, a 2.3% gain over the previous NVFP4 recipe.

## Standalone shared expert with row-local input scaling

At 51,200 positions, D1024 and H256, the same compiled NVFP4 training
schedule exceeded both phase targets in all eight interleaved groups on
RTX 5090 GPU 1. Both arms used the same weights, BF16 input and upstream
gradient, capped SiTU and balanced tuning. The clock includes activation
packing and all three gradients. The optimizer had already published the
weights. Routing, the residual and the optimizer update are outside the
measurement.

| Phase | MXFP8 µs | NVFP4 µs | Speedup | Group range |
|---|---:|---:|---:|---:|
| Forward | 255.98 | 207.39 | **1.234×** | 1.207–1.233× |
| Backward | 698.28 | 508.09 | **1.374×** | 1.369–1.413× |
| Combined | 954.75 | 715.61 | **1.334×** | 1.327–1.354× |

Each phase uses the median of 32 sample means per arm from two runs
with the same tuning cache. Each sample consists of 16 forward/backward
CUDA graph replays. The four groups in each run follow ABBABAAB,
BAABABBA, BAABABBA, ABBABAAB with four seconds between groups.
The pooled ratios use separate medians for the two arms. The group
ranges use within-group ratios. See the [raw samples and tuner records](edu_shared_row.json).

A clean export of `9942230` with fresh tuning caches independently
measured **1.254× forward, 1.366× backward and 1.333× combined**.
All four groups cleared both targets. The JSON keeps this run separate
from the two pooled runs above.

```python
opt.enable_delayed_experts_(saved_input="token", shared_input="row")
```

Use this option before tuning or compiling, with a D1024 H256 shared
expert using RHT128 on a delayed H256 bank. Keep the option on resume.
The shared expert packs its input separately from the routed experts.
For a row with peak magnitude p, divide by
`max(sqrt(max(p, 2**-12)), p/3)` and use an outer scale of 1/512.
The larger of the 4/6 scale candidates is at most 384 before rounding.
The gate restores the row multiplier. Two chunks keep the packed
activations local, and eight adjacent output tiles reuse each down input.

All dW preparation stays in backward. The two transposes use shared
memory, and four Philox streams generate stochastic scale draws directly
in the rounding kernels. The long down and gate/up reductions split
eight and four ways respectively. Tuning varies the chunk count, input
cache hint, gate schedule, down traversal, transpose width and gradient
thread count. Every candidate must match the seed output and gradients.

One initialized batch gave the following relative L2 errors against
FP32. The new scale convention, random sequence and reduction order
change individual values. Convergence and full-model throughput with
this option remain unmeasured. The default stays on global scaling.

| Recipe | Output | dX | dGate | dUp | dDown |
|---|---:|---:|---:|---:|---:|
| MXFP8 | 6.61% | 6.69% | 5.62% | 5.41% | 5.42% |
| NVFP4 global | 21.50% | 25.85% | 26.16% | 25.56% | 23.58% |
| NVFP4 row | 21.51% | 25.83% | 26.05% | 25.55% | 23.66% |

```sh
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.benchmark_shared_situ row.json \
    --shared-dw backward --shared-input row --effort balanced --check-reference
```

## Shared forward with dW preparation in backward

The D1024 H256 shared expert processes 51,200 tokens. The NVFP4
equalizer reads 100 MiB of BF16 input to find the current scale.
The pack reads it again. The new scan visits pairs of rows in reverse
order, ending where packing starts. Each row keeps its original FP32
equalizer and only the final maximum reduction sees half as many values.
The paired path applies to aligned D1024 inputs of at least 8,192 rows.

| Compiled shared expert | Forward (µs) | Backward (µs) | F+B (µs) |
|---|---:|---:|---:|
| MXFP8, paired-run control | 255.22 | 691.19 | 947.31 |
| NVFP4, original scan | 296.09 | 628.93 | 924.83 |
| NVFP4, reverse pairs | 277.49 | 627.59 | 905.24 |

Each NVFP4 build ran against MXFP8 in four interleaved groups.
The original build's MXFP8 forward measured 254.59 µs. Reverse pairs
recovered 18.60 µs of the gap. MXFP8 wins forward with global scaling.
See the [group timings and balanced tuning results](edu_shared_forward.json).

```sh
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.benchmark_shared_situ results.json --shared-dw backward
```

### Packed 1B model with global input scaling

The experimental [post-gradient pass](../benchmarks/packed_situ_combine.py)
in the packed Edu study uses the routed 64-column
reduction to add the shared expert and residual. This saves a 200 MiB
FP32 output write and reread per internal block. The rewrite runs
after differentiation and requires the Torch 2.15 default cast policy.
It applies to the 11 blocks feeding an attention prenorm. The final
block feeds a masked head that indexes the FP32 sum before normalization.
Fusing that block introduced a BF16 rounding step and changed the initial
loss from 5.606438 to 5.606410, so the final block stays unchanged.

| NVFP4 schedule | Input preparation (µs) | Expert forward incl. residual (µs) | Update (ms) | Positions/s |
|---|---:|---:|---:|---:|
| Original scan | 232.6 | 1,352.3 | 211.73 | 241,816 |
| Reverse pairs | 211.8 | 1,331.3 | 211.82 | 241,716 |
| Reverse pairs and internal residual fusion | 211.7 | 1,116.7 | 209.64 | 244,225 |

Input preparation averages 12 blocks. Forward averages the 11 internal
blocks from peak scan through residual addition, excluding routing.
Both use three traces spanning low, median and high attention work.
The update includes the optimizer and host overhead, averaged over
steps 33–96. All 96 batch hashes and all 98 tuning selections matched.
All three replays recorded zero expert repairs. The input optimization
alone was within whole-step noise. The combined gain was 1.0% for this
workload. Separately launched training runs had slightly different first
gradient norms and diverged in later losses, so these timings do not
establish convergence parity.

For a separate check, the same compiled graph alternated between the
old scan plus an explicit FP32 sum and the new path. On two packed
batches from the same initial weights, loss, accuracy and final CUDA RNG
state matched exactly. All 66 direct comparisons of the fused BF16
residual against the explicit FP32 sum followed by a BF16 cast matched
bit for bit. The table reports the L2 difference across all 182 parameter
gradients divided by the first run's gradient norm.

| Batch | Original repeated | Original vs. new | New repeated |
|---|---:|---:|---:|
| 1 | 0.354% | 0.379% | 0.378% |
| 2 | 0.366% | 0.384% | — |

The unchanged graph also varied between backward calls. These two
batches cannot establish the cause or a bound on gradient differences.

## Shared expert backward

The follow-up benchmark isolates one compiled D1024 H256 SiTU shared
expert at 51,200 positions. Both arms use the same master matrices, BF16
inputs and upstream gradient. Both ran balanced tuning. The MXFP8
control chose BF16 cuBLAS weight gradients on both projections. NVFP4
uses MS-EDEN with independent RHT128 signs and 4/6 partner fits.

| CUDA graph | MXFP8 (µs) | NVFP4 with forward dW prep (µs) | MX time / NV time |
|---|---:|---:|---:|
| Forward | 256.45 | 391.19 | 0.656× |
| Backward | 694.27 | 505.19 | **1.374×** |
| Combined | 952.11 | 896.04 | 1.063× |

These are medians across four interleaved groups with 16 replays per
sample. Within-group backward speedups were 1.382×, 1.374×, 1.371×
and 1.370×. See the [timings and tuning results](edu_shared_situ.json). Use
`shared_dw="forward"` for this tradeoff. The default keeps the signs
in backward and allows the tuner to overlap independent GEMMs.

The forward computes both rotated activation layouts on a single grid.
The backward combines stochastic scale rounding with preparing the
weight partner, then starts dW before the parallel input gradient.
Packing X and SiTU separately allowed the compiler to move X preparation
back into backward when the routed branch also saved X. Even a joint
pack could move. Scheduling it with the forward down projection kept
all 12 saves in forward in the generated graph and the CUDA traces.

Across 12 blocks, the shared backward took **6.43 ms versus 8.55 ms**
for MXFP8 (1.329×). At low, median and high attention work the three
ratios were 1.330×, 1.331× and 1.326×. These are trace attributions,
with the same exclusions described below. The earlier NVFP4 path
took 8.13 ms. A separate forward save increases peak allocation by
290 MiB with token saves because routed dW still needs the original input.

Whole-model speed was effectively unchanged at 241,700 versus 241,456
positions/s. The new replay averaged 211.83 ms per update and peaked at
17.67 GiB with zero repairs. Treat this option as a way to shorten
backward. A full training step pays for the extra forward work.
The forward draw policy changes the seeded training trajectory. Only
the isolated comparison with explicitly matched signs and uniforms
tests gradient identity. The 96-update replay checks execution and
timing, and does not establish convergence.

```sh
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.benchmark_shared_situ results.json
```

## Initial expert improvements

1. Routed H256 backward now offers a paired kernel that computes gate and
   up derivatives together. Each 128-channel panel contributes a partial
   route gradient. The tuner tries 64- and 128-column scratch widths where
   legal, while keeping both directional 1×16 weight fits.
2. The shared expert can read each BF16 upstream tile once and use 32 KiB
   of shared memory to prepare both MS-EDEN layouts. Each orientation
   retains its own RHT128 signs. The tuner tries 256 and 512 threads and
   retains separate passes for shapes where they win.
3. A joint forward can scatter the routed input and emit the shared token
   operand in the same pass. With token saves, routed dW can reuse that
   operand too. Each branch keeps its own weight scales and backward
   rotation. The tuner selected four warps for this workload.

## Compiled training

The 12-block encoder has width 1,024, 100 routed experts of width 256,
top four and one shared expert of width 256. Every update packs 51,200
positions, giving 2,048 assignments per expert. The arms use MXFP8
attention, full Muon and the same initial weights and 96 batch hashes.
Times average updates 33–96 in separate processes. Wall time includes
host batch preparation and metric reads. Compilation, profiling, validation
and saves are outside the timed window.

| Recipe | Forward + backward and transfers (ms) | Optimizer (ms) | Wall (ms) | Positions/s |
|---|---:|---:|---:|---:|
| MXFP8 control | 220.73 | 43.09 | 264.64 | 193,473 |
| NVFP4 before | 176.35 | 39.75 | 216.89 | 236,062 |
| Both backward changes | 173.22 | 39.95 | 213.97 | 239,287 |
| Also share forward input | 171.34 | 39.94 | 212.05 | 241,456 |

The final run peaked at 17.39 GiB allocated and recorded zero expert
repairs. Recorded Gram, Muon and attention selections matched the NVFP4
control. Small whole-model differences can include clock variation.

Three additional CUDA traces cover the same low, median and high
attention-work batches. Times below average the traces and sum 12 blocks,
excluding routing, the optimizer and gaps. The last two rows are subsets.

| Expert work | Before (ms) | After (ms) |
|---|---:|---:|
| Combined forward | 14.49 | 12.60 |
| Routed backward | 31.65 | 28.82 |
| Shared backward | 8.89 | 8.13 |
| **Total** | **55.03** | **49.55** |
| Routed SiTU derivative | 7.55 | 4.36 |
| Shared upstream packing | 2.46 | 1.58 |

The revised attribution excludes the residual-gradient add and the
final-head gradient conversion from shared backward in both recipes.
The prior 10.32 ms NVFP4 figure included this work. With the revised
boundaries, MXFP8 measured 40.04 ms for routed backward and 8.55 ms for
shared backward. Use the isolated graphs above for a direct comparison.

## Isolated comparison

Run the following on an idle SM120 GPU, changing capacity to 512 or 1024
for the smaller loads.

```sh
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.benchmark_packed_expert_reuse results.json --capacity 2048
```

The benchmark fixes the routes, publication format and dW tiles. It
compares CUDA graphs after weight publication, with eight replays per
sample and four interleaved groups separated by four seconds. The groups
use ABBABAAB, BAABABBA, BAABABBA and ABBABAAB. The joint comparison
includes branch addition and its backward. Independent branch timings
use separate upstream tensors and do not add to the joint timing.

Speedups below compare the previous and new NVFP4 paths. Both arms use
64-column scratch at 2,048 assignments and 128 columns at the smaller
loads. The shared comparison fixes both dW tiles at 64×64 to isolate
the packing change. The compiled model can tune these independently.

| Assignments/expert | Routed backward | Shared backward | Joint forward | Joint backward | Joint F+B |
|---:|---:|---:|---:|---:|---:|
| 512 | 1.118× | 1.036× | 1.090× | 1.032× | 1.048× |
| 1,024 | 1.119× | 1.007× | 1.069× | 1.045× | 1.052× |
| 2,048 | 1.113× | 1.042× | 1.080× | 1.074× | 1.076× |

At 2,048 assignments per expert, the joint graph fell from 6.175 to
5.739 ms. Each of the four groups measured a 1.076× forward-plus-backward
speedup to three decimal places.

For three matched random seeds the benchmark checks outputs, input
gradients, all weight gradients, route gradients and final CUDA RNG state
for exact equality. Full training is a separate check. The two compiled
NVFP4 runs began at loss 5.606438 with gradient norms 91.28151 and
91.28172 and diverged slightly thereafter. The short replay does not
establish convergence parity.
