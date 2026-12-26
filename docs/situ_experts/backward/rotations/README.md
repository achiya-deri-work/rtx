# H128 SiTU expert rotation and packing on RTX 5090

The [next study](../small/README.md) keeps RHT16 fixed and compares
the new derivative schedule against these plans and fused MXFP8.

For the experimental NVFP4 SiTU expert backend, try
`situ_route_gradient="hidden", situ_rotation_size=16` on the larger
workloads below. The default remains 128. Select the numerical recipe
before autotuning. Each size has a separate tuning key. Neither shared
experts nor dense SiTU change. The [layer guide](../../../situ_experts.md)
covers the other options.

The two operands of each backward GEMM receive the same signed,
orthonormal Hadamard transform along their common reduction dimension.
Shorter transforms stop the XOR butterfly earlier and use the matching
inverse square root. They retain the 128-element sign period, 16-element
scales, MS-EDEN correction, stochastic scale rounding and partner 4/6
selection. At 16 values per lane the 16-point butterfly stays in registers.
Quantized results can change. All three choices produce identical forward
outputs for fixed inputs.

## Routed training path

[Final timing groups](mx.json) compare two NVFP4 forward recipes with
different backward paths. The control uses the existing fused MXFP8
backward with power-of-two outer factors. The candidate uses the hidden
route estimate and RHT16. Both pay for current maxima. Each measurement
covers fixed shuffled routes, gather, SiTU, combine and all four gradients.
It excludes router decisions, shared experts, optimizer and graph capture.

Torch 2.15.0+cu132, CuTe DSL 4.9, HOME RTX 5090s. Each row uses one GPU
for both arms. Plans match the [earlier H128 run](../h128/mx.json).
Each event sample averages ten CUDA graph replay pairs. After warmup we
measured ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four seconds
between groups. A is MXFP8. Times are pooled medians in microseconds.
Speedups are reciprocals of the median of four within-group ratios of
candidate and control medians. Higher favors the candidate.

| Tokens | D | Experts × slots | Top k | GPU | MX B | RHT16 B | F | B | F+B |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 512 | 32 × 512 | 4 | 0 | 88.1 | 110.6 | 1.176× | 0.798× | 0.926× |
| 8,192 | 512 | 32 × 1024 | 4 | 0 | 186.0 | 183.6 | 1.076× | 1.014× | 1.033× |
| 3,072 | 768 | 36 × 512 | 6 | 0 | 151.9 | 145.8 | 1.114× | 1.041× | 1.068× |
| 7,680 | 768 | 36 × 1280 | 6 | 1 | 423.0 | 305.2 | 1.052× | 1.387× | 1.278× |
| 12,288 | 768 | 36 × 2048 | 6 | 1 | 768.1 | 467.5 | 1.023× | 1.647× | 1.430× |
| 4,096 | 1024 | 64 × 512 | 8 | 1 | 424.7 | 298.3 | 1.010× | 1.420× | 1.269× |

Three workloads cleared 1.35× backward in each of the four groups.
The three smaller workloads still need 33–46 µs per backward pass to
reach that target. The D512/4,096 case needs to drop from 110.6 to
65.3 µs. Keep MXFP8 for that shape when latency matters.

A [direct RHT16 versus RHT128 comparison](isolated.json) held both layouts
at 256 threads for the 32-column packs. Shorter rotations alone sped up
backward by 1.049× at D768/7,680, 1.067× at D1024/4,096 and 1.078× at
D512/4,096. The harness checked identical compiled forward outputs.
[Initial comparisons](both_wide.json) used this same layout against MXFP8.

## Numerical checks

[Three paired seeds](training.json) used the 30,232,332-parameter byte
decoder, six layers, D512, 16 routed H128 experts, top-4, H512 shared
expert and AdamW with FP32 masters. Each run consumed 2,457,600 training
targets in 600 updates of 8 × 512, with 65,536 disjoint validation
targets. Initialization and train and validation token hashes agree
across all arms per seed. Only the routed rotation changes between EDEN
arms. The MXFP8 arm uses its own routed and shared recipes. Common
evaluation uses BF16 experts for all three sets of weights.

| Recipe | Loss 711 | Loss 712 | Loss 713 | Mean loss | Byte accuracy | Common loss |
|---|---:|---:|---:|---:|---:|---:|
| MXFP8 backward | 1.0697 | 1.0908 | 1.0708 | 1.0771 | 67.02% | 1.0761 |
| RHT128 | 1.0689 | 1.0943 | 1.0773 | 1.0802 | 66.89% | 1.0792 |
| RHT16 | 1.0721 | 1.0820 | 1.0692 | 1.0744 | 66.97% | 1.0731 |

The EDEN training runs used the initial layout for X. The final layout
change was verified byte for byte on isolated packs. Training was not
repeated after this scheduling change. Two superseded probes before the
host cache fix were stopped and excluded. Their validation losses at step
100 differed from the fresh runs by up to 0.0023, so the matched seeds
and hashes do not imply bitwise deterministic trajectories.

The sign of the difference changes by seed. This checks short training at
one width. It does not establish long-run equivalence or convergence for
the larger timed models. Timings use E32 at D512. Training uses E16.

[Gradient samples](gradients.json) compare all gradients with an unquantized
FP32 SiTU reference on the same BF16 inputs. Eight fresh input and upstream
gradient pairs use fixed weights and routes per shape. Sparse keeps 15% of
upstream rows in expectation. The outlier case multiplies every 97th upstream
channel by 16. The Muon diagnostic normalizes each gate, up and down matrix
separately, applies five FP32 Newton–Schulz iterations with zero initial
momentum, then computes one cosine across the concatenated updates.

| D / tokens | Recipe | Normal cosine | Sparse cosine | Outlier cosine |
|---|---|---:|---:|---:|
| 512 / 4,096 | MXFP8 | 0.9741 | 0.9720 | 0.9758 |
| | RHT128 | 0.9451 | 0.6642 | 0.9457 |
| | RHT16 | 0.9447 | 0.7649 | 0.9446 |
| 768 / 7,680 | MXFP8 | 0.9783 | 0.9648 | 0.9785 |
| | RHT128 | 0.9543 | 0.8955 | 0.9531 |
| | RHT16 | 0.9540 | 0.9226 | 0.9521 |

Sparse updates remain a meaningful weakness against MXFP8. At D768
RHT16 lowered sparse gate/up relative L2 from 25.91% to 24.79%, while
outliers raised it from 25.94% to 26.44%. The training runs used AdamW.
The Muon calculation measures the first direction only.

## What changed and what to try next

- [Packing comparison](cta.json) uses 128 rows × 32 columns, 16 values per
  lane. Switching from 128 to 256 threads kept the packed data, scales and
  factors byte-identical. At RHT16 the token gradient gather improved from
  39.21 to 35.77 µs at D768 and 37.38 to 34.28 µs at D1024. The packed X
  partner rose from 39.64 to 40.93 µs at D1024. Keep 128 threads for X.
  Keys are the earlier H128 shape index and rotation size. Op 0 is G and
  op 1 is X. Each arm has eight samples of 12 isolated replays.
- [Host cache probe](compile_cache.json) counted hits and misses over two
  sets of 20 repeated calls after warmup. Keying the row cast by rotation
  size instead of object identity changed 40 misses to 40 hits. Each tuple
  records synchronized wall ms per call, hits and misses. Other jobs were
  active. Captured replay timings exclude this Python overhead.
- [Exploratory screens](screens.json) used short interleaved runs without
  gaps on D512/4,096 and D768/7,680. Removing the rotation gave 1.197×
  and 1.120× against RHT128. Skipping correction, partner 4/6 or stochastic
  scale rounding individually gave at most 1.031×. The cached-weight
  diagnostic deliberately reused warmup packs across different sign draws,
  so those gradients are invalid. Even the combined stripped D512 path
  reached only about 0.97× MXFP8 by ratio of separate screens. This is
  evidence against cutting more precision from the current layout.
- [Torch simulation](simulation.py) and [samples](simulation.json) explore
  four experts, top-2, eight draws and decoded operands. The weighted Z
  calibration uses a decoded peak approximation. At D768 on normal data,
  applying RHT16 only to dW gave 0.9569 Muon cosine. Square 16×16 weights
  with unrotated weight reuse and RHT16 dW gave 0.9534. MXFP8 dW with
  RHT16 elsewhere gave 0.9673, up from 0.9568 with RHT16 everywhere.
  These are numerical projections. A mixed kernel still needs a timed
  implementation. For small shapes, prioritize avoiding the second
  token-axis pack and gradient intermediates.

## Validation

The initial dense and expert suites passed 123 tests. After the cache
fix, 24 focused tests passed, including compile, replay and cache hits.
Compute Sanitizer 13.2 memcheck passed the final 15 cast and independent
oracle cases with zero device memory errors. The check disables CUDA API
reporting for the [known driver entry point probes](../h128/README.md).

## Reproduce

```bash
report=docs/situ_experts/backward/rotations
out=$(mktemp -d)
python -m benchmarks.compare_situ_experts "$out/timing.json" --plans "$report/mx.json" \
  --plan-shapes --route-gradient hidden --rotation-size 16 --control fused_mx rht128 --replays 10
python -m benchmarks.check_situ_rotations "$out/gradients.json" --plans "$report/gradients.json"
PYTHONPATH=.:tests python -P "$report/simulation.py" "$out/simulation.json"
for size in 128 16; do
  python -m benchmarks.train_dense_situ hidden "$out/rht$size" --experts --rotation-size "$size" --steps 600
done
python -m benchmarks.train_dense_situ mx "$out/mx" --experts --steps 600
python -m pytest -q tests/test_situ_experts.py tests/test_situ_eden.py
compute-sanitizer --tool memcheck --report-api-errors no --error-exitcode 88 python -m pytest -q tests/test_situ_experts.py -k 'gradient_cast_pack or hidden_oracle'
```
