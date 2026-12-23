# Dense NVFP4 SiTU-GLU with shape-specific output tiles

See the [three-seed convergence study](dense_situ_convergence.md) and [interactive training curves](dense_situ_convergence/index.html) for learning behavior.

The biggest gain is on the smallest layer. Its two weight gradients now use 48 and 96 CTAs instead of 12 and 24. On the widest layer, keep both original 128×128 GEMMs. The [previous profile](dense_situ_reprofile.md) explains the choice of experiments.

## Compiled layer results

HOME RTX 5090, Torch 2.15.0+cu132, CuTe DSL 4.9. Median CUDA event times in µs from the MXFP8 comparison. The control uses NVFP4 regional 4/6 forward, BF16 hidden, recomputation and MXFP8 backward. The candidate uses row 1×16 adaptive 4/6, BF16 preactivations, paired RHT-128 and MS-EDEN NVFP4 backward with stochastic E4M3 scale rounding. These are synthetic layer runs including preparation and RNG. They exclude norms, optimizer, MoE and compilation. The forward algorithms differ, so F+B includes both changes.

| Tokens × input × hidden | GPU | F | B | F+B | B vs MXFP8 | B group range | F+B vs control | F+B vs previous NVFP4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 × 768 × 256 | 1 | 31.73 | 59.39 | 91.22 | 1.966× | 1.930–1.966× | 2.141× | 1.098× |
| 4096 × 512 × 1280 | 1 | 59.33 | 137.18 | 196.96 | 1.523× | 1.512–1.540× | 1.653× | 1.036× |
| 4096 × 512 × 1280 | 0 | 61.82 | 143.36 | 205.14 | 1.500× | 1.490–1.575× | 1.650× | 1.025× |
| 8192 × 768 × 1536 | 1 | 140.22 | 323.55 | 463.23 | 1.741× | 1.738–1.749× | 1.880× | 1.024× |
| 8192 × 1024 × 2560 | 0 | 265.78 | 544.48 | 810.94 | 1.850× | 1.838–1.850× | 1.758× | 1.030× |

Each pair ran ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps after warmup. Each observation used a fresh forward followed by backward in separate CUDA graphs under fullgraph Inductor. Ratios divide arm medians within the same pair. The last column uses separate interleaved pairs against the previous tuned NVFP4 schedules. The ranges describe four groups from one session.

[Selected schedules](dense_situ_tiles/selected.json) · [Small and medium](dense_situ_tiles/compact-pairs.json) · [Medium repeat](dense_situ_tiles/medium-pairs.json) · [Large](dense_situ_tiles/large-pairs.json) · [Wide and earlier trials without smaller tiles](dense_situ_tiles/first-pairs.json)

### Sensitivity to switching kernels

At 4096 × 512 × 1280, the second consecutive candidate backward often cost about 14 µs less than the first after switching from the MXFP8 control. Cache effects are a hypothesis. We repeated the same orders and gaps with eight fresh forward/backward pairs per observation. Each observation averages all eight pairs, including the first. The selected schedule stayed fixed.

| Device | MXFP8 B µs | NVFP4 B µs | B speedup | B group range | F+B vs control | F+B vs previous NVFP4 |
|---|---:|---:|---:|---:|---:|---:|
| [GPU 0](dense_situ_tiles/batch0-pairs.json) | 215.04 | 130.44 | 1.649× | 1.645–1.655× | 1.766× | 1.047× |
| [GPU 1](dense_situ_tiles/batch1-pairs.json) | 206.90 | 124.75 | 1.659× | 1.654–1.664× | 1.770× | 1.054× |

The 1.5× backward goal holds across these consecutive batches. Single observations are borderline on this shape. A [fresh tuner selection](dense_situ_tiles/retuned-pairs.json) with scalar scale stores reached 1.486× on GPU 1 in the single-pair test. An isolated layer cannot establish cache behavior inside a model.

## What changed

The [new medium profile](dense_situ_tiles/report.json) uses 12 timeline replays on GPU 0 and per-node Nsight Compute kernel replay on GPU 1, using the same procedure as the [prior measurements](dense_situ_reprofile/report.json). The backward kernel sum fell from 129.33 to 119.25 µs. Backward L2 traffic rose from 291.84 to 321.45 MB.

| Medium kernel | Previous µs | New µs | Finding |
|---|---:|---:|---|
| Hidden gradient, derivative and both rotations | 46.62 | 43.04 | 95 registers per thread and zero local load/store sectors |
| Forward gate/up, SiTU and packing | 31.60 | 28.64 | Shared bank conflicts fell from 2,508,833 to 377,404 |
| Down dW | 14.08 | 8.77 | Tensor activity rose from 17.4% to 26.8% |
| Gate/up dW | 14.37 | 13.63 | Tensor activity rose from 34.4% to 38.9% |

### P0 — Paired rotation and correction

[Diagnostic ablations](dense_situ_tiles/screen.json) on the medium kernel measured 49.14 µs intact, 34.94 µs without rotation and 46.81 µs without the correction. Those two shortcuts change the result. Plain reciprocal multiplication also changed 14 BF16 scales. The retained `wide_refine` variant shares one rounded reciprocal over 16 values, corrects each quotient with two FP32 FMAs, unrolls two iterations and issues one paired store. The explicit b-product followed by a-FMA preserves the rounding order in both norm and dot. [Kernel measurements](dense_situ_tiles/rs.json) include comparisons of both FP4 payloads and both corrected scale arrays.

The fast branch requires every magnitude at least 2⁻⁸⁰ and the truncated scale in [2⁻⁶⁴, 2³²]. A nonzero quotient then has magnitude at least 2⁻¹¹² and at most 6.375 from truncating the maximum divided by six to five significant bits. The reciprocal and estimate stay normal. A nonzero residual has spacing at least 2⁻¹⁰⁸ because a normal input has 24 significant bits and the scale has only five. One residual correction reduces the relative error before final rounding to order 2⁻⁴⁶. With the divisor significand an integer from 16 to 31 times a power of two, the exact normalized quotient lies at least 1/62 ULP from a midpoint. A power-of-two divisor is exact in range. Zeros and out-of-range groups use ordinary division. The small layer keeps its separate derivative strips.

### P1 — Forward shared memory

The striped gate layout assigns four rows to each warp and folds row and column bits into the shared-memory bank index. Lanes 16 apart still share exactly one 1×16 scale. Square scaling retains the original mapping. The [isolated screen](dense_situ_tiles/gate.json) compares the preactivation bytes, packed values and scales for every variant. The chosen variant is stripe2.

### P2 — Small weight gradients

The two dW grids have independent output tiles. TMA still transfers complete native 128-row scale blocks. Each 64-row half selects its scale fragment eight bytes apart in shared memory, including on later persistent iterations. Smaller tiles use K128 and FP32 accumulation with no split reduction, extra packing or global workspace. The selected down and gate/up tiles in shape order are 64×64 for both, 64×128 for both, 64×128 paired with 128×128, and 128×128 for both. The [isolated GEMMs](dense_situ_tiles/dw2.json), [stage and worker sweep](dense_situ_tiles/s1.json) and [compiled backward screen](dense_situ_tiles/search.json) show how the gains vary. The alternate worker counts stay outside the implementation.

## Tuning and validation

The experimental pre-capture tuner uses output tile counts relative to SM count to seed candidates. It includes the old schedule and can change down and gate/up separately. Its cache revision is 7. All [32 cold trials](dense_situ_tiles/trials.json) passed, with maximum relative L2 below 0.000018 against the tuner's reference schedule. A new process recovered all [four winners](dense_situ_tiles/cold.json) with zero trials. The table uses the explicit selected schedules. A fresh search can choose other scale stores and K stages.

Matched draws gave identical outputs and all three gradients against the previous schedules on the measured panel. The tests cover partial gradients, zero and extreme gradients, unaligned input, changed operands on persistent grids, graph replay and ordinary and grouped ping-pong paths. These results establish implementation checks. They do not measure convergence.

```bash
python -m pytest -q tests/test_situ_eden.py tests/test_pingpong.py tests/test_nvfp4_gate_epilogue.py
python -m benchmarks.study_situ_adjoint refine.json --study refine --indices 1 2 3
python -m benchmarks.compare_fused_situ_eden pairs.json --backward \
  --plans docs/dense_situ_tiles/selected.json --control-plans docs/dense_situ_reprofile/plans.json
# To repeat the consecutive comparison, select just the medium row.
python -c 'import json; print(json.dumps(json.load(open("docs/dense_situ_tiles/selected.json"))[1:2]))' > medium.json
python -m benchmarks.compare_fused_situ_eden consecutive.json --backward --replays 8 \
  --plans medium.json --control-plans docs/dense_situ_reprofile/plans.json
```
