# Fixed-scale projection packing investigation

The D512 4K O projection and D768 16K O projection still miss the forward target. The [training study](projections.md) uses the original pair pack in every case. The following CuTe candidates are confined to [a separate probe](../../benchmarks/probe_eden_pack.py).

A pair of lanes owns one group of 16 consecutive BF16 values. Both lanes load eight values, compute the shared peak and try divisors four and six. They keep the original FP32 error test, reduction order and payload layout. This experiment changes the calculation of candidate scale factors. It leaves stochastic gradient arithmetic untouched.

1. With outer factors 2⁻⁷ and 2⁻¹⁰ the divisor is constant. Multiply by its reciprocal, then clamp to the finite positive normal E4M3 range. Convert the selected E4M3 code into an FP32 factor by rebiasing its exponent. The CPU check matched the existing scale codes at all 32,640 nonnegative finite BF16 peaks for both divisors and both outer factors. It also matched all 119 legal normal scale factors for each outer factor.
2. The reciprocal used to quantize individual values now has a bounded normal argument. Try a hardware reciprocal followed by an FP32 correction using two fused multiply-add operations. The scale check above does not qualify this operation.
3. Separately try direct E2M1 to BF16 pair decoding for the squared-error calculation. Both the original FP16 and the new BF16 intermediate can represent all E2M1 codes exactly.

Offline compilation with CuTe DSL 4.9.0 for SM120a, optimization level 3, width 512, 128 threads per CTA and the original 128 × 128 scale mapping gave the following counts. The instruction totals include both sides of branches, slow paths, and padding. They cannot predict runtime.

| Candidate | Static instruction slots | BRA | MUFU | Registers per thread | Local bytes |
|---|---:|---:|---:|---:|---:|
| Original | 744 | 32 | 10 | 40 | 0 |
| Rebiased scale | 616 | 14 | 8 | 40 | 0 |
| Also corrected reciprocal | 536 | 2 | 4 | 40 | 0 |
| Also BF16 pair decode | 536 | 2 | 4 | 40 | 0 |

## Device screen

Run `python -m benchmarks.probe_eden_pack /tmp/pack.json` on an idle SM120 device. Compare every returned byte with the original pack for the peak sweep and fresh random inputs on captured graphs. For each shape and candidate time 16 blocks of 96 replays in randomized order after four warmup rounds. A candidate needs a separate whole-projection forward and backward test against MXFP8 before entering the performance scorecard.

## Measured results

Both the [5090](pack5090.json) and [5060 Laptop](pack5060.json) matched the original bytes in the peak sweep and on three random inputs for each of the four shapes. The [projection comparison](../../benchmarks/compare_eden_pack.py) takes the fastest **alternative** on the isolated screen, then measures the original and alternative at the same training schedule. A second comparison times the new plan against MXFP8 after equal four-plan searches. It verifies forward output, both gradients and generator advance across three new graph inputs against the original NVFP4 implementation. The speed comparisons use four interleaved groups with four-second gaps and 12 replays per observation.

[5090 training samples](pairedpack5090.json) · [Laptop training samples](pairedpack5060.json) · [Group ranges and percentiles](scorecard.csv)

| Projection | Variant on 5090 | Forward vs original | Joint vs original | F / B vs MXFP8 | Passing groups F / B |
|---|---|---:|---:|---:|---:|
| 4K D512 O | corrected reciprocal | 1.073× | 1.013× | 1.071 / 1.124 | 0 / 0 |
| 4K D512 QKV | corrected reciprocal | 1.053× | 1.014× | 1.485 / 1.090 | 4 / 0 |
| 8K D768 O | also BF16 decode | 0.980× | 0.985× | 1.540 / 1.369 | 4 / 4 |
| 16K D768 O | also BF16 decode | 1.011× | 1.003× | 1.330 / 1.778 | 0 / 4 |

At 4K O the isolated 5090 pack medians were 4.09–4.10 µs across all four implementations. Whole-projection results show a larger difference. On the laptop, some within-NVFP4 group ratios varied by more than an order of magnitude. Use the laptop for correctness evidence only. Keep the training pack unchanged pending a larger end-to-end benefit.

## Forward output tiles

[Original pack](forward-tiles.json) · [Alternative pack](forward-tiles-fast.json)

At 4K D512 O, changing from 128×128 to 64×128 doubles the grid from 128 to 256 CTAs. The isolated training forward was 0.999× and 1.000× as fast with the two pack versions. On the original pack the profiled GEMM changed from 4.67 µs to 4.77 µs. Increasing parallelism by itself did not help.

At 16K D768 O, retaining the 128×128 output tile and increasing K staging from 128 to 256 gave 1.052× and 1.068× on held-out forward replays. The profiled GEMM with the alternative pack took 18.86 µs. The pack itself took 9.15 µs. Both forward tiles and the three alternate plans reproduced native fixed-scale outputs exactly on three seeds.

The [combined training run](projwidepack.json) and [independent repeat](projwidepack_repeat.json) compare K256 plus BF16 pair decode against the prior four-way MXFP8 winner on the same 5090. The training schedule uses joined partners, fused peaks, 64×128 dW and K256. All eight groups passed both phase gates. Speedups were 1.384× / 1.786× and 1.379× / 1.786×. With K256 held fixed, the alternative pack contributed 0.6–0.8% forward and **lost** 0.6% jointly. These two runs are specific to GPU 0.

### Second-board check

Hold the selected schedules fixed. Repeat the timing with the existing
packer on both boards and with the alternative on GPU 1. The exact checks
on the alternative include output, both gradients and RNG advance.

| HOME board | Pack | Forward | Backward | Joint | Forward groups at 1.35× |
|---|---|---:|---:|---:|---:|
| 0 | [Original](projwidebase0.json) | 1.380× | 1.803× | 1.689× | 4/4 |
| 1 | [Original](projwidebase1.json) | 1.351× | 1.805× | 1.682× | 3/4 |
| 1 | [BF16 pair decode](projwidepack1.json) | 1.356× | 1.791× | 1.672× | 3/4 |

The slowest forward groups on GPU 1 reached 1.34165× and 1.34683×.
Both arms cleared 1.20× in every backward group. With K256 held fixed
on GPU 1, the alternative gained 0.22% forward and lost 0.55% jointly.
Keep the existing pack. The [coverage table](coverage.csv) leaves this
shape open and reports both original-pack runs. The full [scorecard](scorecard.csv)
retains all results.

## Random-number generation

The [compiler setting comparison](projrng.json) used the previous four-plan winners for the three 4K D512 shapes. With Inductor's `fallback_random=True`, the random tensor needed by backward moved to forward. On 4K O, generator offsets before forward, after forward and after backward were 28, 32 and 32. Standard compilation gave 28, 28 and 32. Replaying just the backward graph reused the precomputed draws in the first case. All complete replays advanced the generator. Rewinding reproduced the gradients. With native random generation the projection VJPs also matched eager PyTorch exactly at the same seed.

The [backward-only experiment](projdraw.json) makes the random tensor depend on the incoming gradient's device and marks the operator as seeded and nondeterministic. It uses the native generator in the backward graph. Both seed controls and gradients still matched. These tests use isolated copies of the training modules.

| 4K D512 | Native draws moved to F, F / B / joint vs default NVFP4 | Native draws in B, F / B / joint vs default NVFP4 |
|---|---:|---:|
| O | 0.708 / 1.237 / 1.047 | 0.987 / 1.003 / 1.001 |
| QKV | 0.733 / 1.185 / 1.027 | 0.972 / 1.019 / 1.006 |
| GQA | 0.721 / 1.231 / 1.044 | 0.992 / 1.003 / 1.001 |

Neither experiment cleared both gates. In the O trace both implementations that drew in backward paid about 5 µs before the first distribution kernel. Gradient packing began after 8.16 µs with default lowering and 7.84 µs with the native operator.

[Dense SiTU results](denserng.json) use the same native backward operator. The 4K D512 H1280 backward median reached 1.34974× and passed two of four groups. The 8K D768 H1536 case reached 1.481× and passed four. The 2K D768 H256 case reached 1.042×. All dense gradients matched a separately compiled native-draw reference exactly on three seeds. Eager and compiled weight gradients matched. Eager dX had a few different BF16 values, including 12 of 2,097,152 on the first 4K replay. The dX check against eager uses relative tolerance 1/128 with zero absolute tolerance. This is distinct from the exact compiled comparison. No change to the default random stream is recommended.

## Reproduce

Use one idle SM120 device. The two full-projection comparisons require the original pinned study checkout with the experimental code in this tree.

```bash
out=$(mktemp -d)
python -m benchmarks.probe_eden_pack "$out/pack.json"
python -m benchmarks.compare_eden_pack "$out/pack.json" "$out/paired.json" 0 3 1 2
python -m benchmarks.probe_eden_forward_tiles "$out/base.json"
python -m benchmarks.probe_eden_forward_tiles "$out/fast.json" --pack "$out/pack.json"
python -m benchmarks.compare_eden_wide_pack "$out/wide.json"
python -m benchmarks.compare_eden_wide_pack "$out/base-k256.json" --original-only
python -m benchmarks.compare_eden_rng "$out/lowering.json" --profile
python -m benchmarks.compare_eden_draw "$out/native.json"
python -m benchmarks.compare_eden_draw "$out/dense.json" --dense
```

## Graph scope

[Traces, exact groups and per-call times](graphscope.json). Run `python -m benchmarks.profile_eden_graph_scope "$out/scope.json"`. Keep each compiled function and schedule fixed. Compare one call per forward and backward CUDA Graph with six independent calls in each graph. Each call uses separate activations, weights and upstream gradients. The dense test uses the original wide derivative. Require the generator to advance in NVFP4 backward only, changed gradients on a new replay and exact gradients on rewind. Check the first call against FP32 and all calls for finiteness.

| 4096 rows, D512 | One call F / B | Six calls F / B | NVFP4 backward nodes, one → six |
|---|---:|---:|---:|
| O | 1.062 / 1.119 | 0.966 / 1.267 | 10 → 50 |
| QKV | 1.436 / 1.094 | 1.405 / 1.270 | 9 → 44 |
| GQA | 1.383 / 1.051 | 1.276 / 1.185 | 9 → 44 |
| SiTU H1280 | 1.680 / 1.337 | 1.628 / 1.462 | 16 → 86 |

All six-call QKV and SiTU groups clear both targets. The two scalar fill kernels occur once at the beginning of backward, accounting for ten fewer launches than six individual replays. These comparisons also change the working set and reuse distance. Dense backward per call actually increased from 102.94 to 104.59 µs. MXFP8 increased more. These are independent invocations without the surrounding transformer. The single-call scorecard is unchanged.
