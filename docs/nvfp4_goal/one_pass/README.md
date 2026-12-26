# Preparing normalized H128 experts in one launch

**E32 clears 1.35× forward in all 16 groups across 4K and 8K tokens.** Its backward still misses. E64 and E128 improve in forward but still miss that target. This is a separate numerical policy for RMS-normalized inputs. The [dynamic scorecard](../coverage.csv) is unchanged.

[CuTe kernel](../../../benchmarks/situ_one_pass.py) · [Training graph benchmark](../../../benchmarks/compare_situ_one_pass.py) · [Byte tests](../../../tests/test_situ_one_pass.py) · [Training study](../../../benchmarks/train_situ_one_pass.py)

## What changed

Before the first GEMM, one grid prepares both orientations of the gate/up and down weights and scatters each quantized token to its assigned slots. A weight CTA packs a 64 × 64 tile. Each warp owns a 16 × 16 square and the two layouts share the same 4/6 decision. A token CTA packs 16 slices of 256 channels. Two lanes fit a 16-channel group and each destination receives the same payload. One thread publishes constant outer factors for subsequent kernels. No other CTA reads that write. Pack CTAs use the constants directly. There is no cross-CTA waiting or stale weight reuse.

This removes the weight peak scans, token maximum, per-token square-root equalization and reduction launches. The X multiplier is 2⁻⁷, the two weight multipliers are 2⁻¹⁰, and the SiTU intermediate retains 2⁻⁴. The 4/6 block scales remain data dependent. The 4 and 6 candidates can cover input magnitudes through 14 and 21 respectively, and weight magnitudes through 1.75 and 2.625. Larger outliers can clip. Equalization is unity, including in the adjoint. Backward keeps RHT16 where the original used it, MS-EDEN and stochastic rounding of corrected gradient scales.

## Complete routed layer

[GPU 0](oneconfirm0.json) · [GPU 1](oneconfirm1.json) · [Medians, p95, p99, all groups](timings.csv) · [Initial screen 0](onepass0.json) · [Initial screen 1](onepass1.json)

Each ratio divides control time by candidate time. NV is the previous dynamic policy. MX is true MXFP8 in both directions. Low F is the lowest of four forward groups versus MX. Each row uses the same candidate for both directions. E32 uses D512 top four, E64 uses D1024 top eight and E128 uses D768 top four. H is always 128.

| Experts / local tokens | GPU | F vs NV | F+B vs NV | F vs MX | Low F | B vs MX | F+B vs MX |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 / 4,096 | 0 | 1.216 | 1.095 | 1.394 | 1.390 | 1.049 | 1.158 |
| 32 / 4,096 | 1 | 1.177 | 1.069 | 1.375 | 1.371 | 1.031 | 1.142 |
| 32 / 8,192 | 0 | 1.150 | 1.044 | 1.444 | 1.418 | 1.208 | 1.280 |
| 32 / 8,192 | 1 | 1.141 | 1.047 | 1.440 | 1.424 | 1.248 | 1.307 |
| 64 / 4,096 | 0 | 1.033 | 1.012 | 1.311 | 1.306 | 1.837 | 1.644 |
| 64 / 4,096 | 1 | 1.035 | 1.018 | 1.314 | 1.310 | 1.893 | 1.679 |
| 128 / 8,192 | 0 | 1.067 | 1.035 | 1.207 | 1.202 | 1.919 | 1.626 |
| 128 / 8,192 | 1 | 1.065 | 1.027 | 1.209 | 1.205 | 1.950 | 1.646 |

The two HOME RTX 5090s ran Torch 2.15.0+cu132 and CuTe DSL 4.9 with fullgraph compilation and separate forward and backward CUDA Graphs. Each invocation starts with BF16 weights and input. The timing includes packing, both projections, SiTU, FP32 combine and every gradient including the route gradient. It uses fixed shuffled balanced assignments. Shared experts, routing decisions and optimizer costs appear only in training. Both formats retain the previous benchmark schedules with no retuning. The preliminary screen explored three CTA orders and an L2 evict-first hint on the weight loads. Confirmation locked interleaving with that hint across all four workloads. GPU 1 reversed comparison and capture order. Each pair uses ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps and 16 observations per arm, each averaging 12 consecutive replays. Ratios are the reciprocals of median within-group candidate/control ratios.

All 14 tensors matched separate launches at the same scale policy across fresh draws, including zero, tiny and clipping cases. In the E32 8K synthetic checks, forward relative L2 against FP32 was 24.41% for dynamic NV, 24.43% for this fused policy and 6.57% for MX. Gate/up gradient errors were 26.19%, 26.15% and 6.63% respectively. These synthetic draws cannot establish convergence. The initial screens also compare the earlier fixed-weight schedule, which still scans and equalizes X. The new comparison against dynamic includes the change in arithmetic.

### Earlier alternative

[Issuing independent reads](../../../benchmarks/probe_situ_reduce_loads.py) before accumulating in route order left [isolated combine and dX times](read0.json) essentially unchanged on E32 at 8K. Warm combine took 8.28 µs in the original and direct-read variants. A warp broadcast took 10.23 µs. Warm dX measured 8.18–8.19 µs. These variants never entered the runtime.

## Matched short training

The 49,112,844-parameter causal decoder has 16,082,700 active parameters, six D512 layers, H128 experts, E32 top four and a shared H512 SiTU. Each optimizer and initialization saw the same 4,915,200 TinyStories byte targets in 600 updates, with 131,072 disjoint held-out targets evaluated every 100 steps. The three seeds change initialization but share the data. All runs use MXFP8 QKV and O, BF16 attention, NVFP4 shared experts, RMSNorm, QK norm, live balanced routing and fullgraph model compilation. AdamW runs on GPU 0. GPU 1 uses Muon on the logical matrices and AdamW on remaining parameters.

Only the routed experts change. Dynamic uses the previous NVFP4 control. Fused uses the normalized one-launch NVFP4 prototype. The MX arm switches the routed bank alone to MXFP8 forward and backward. The training JSON files retain the common parent model metadata. Read `routed_policy` for the actual routed arithmetic and `routed_mx_plan` for the MX configuration. The filename prefix records projection precision. The script changes the routed implementation inside one isolated process. These results do not change the runtime or first-hit cache.

[Per-seed measurements](training.csv) · [Raw runs](train/) · [Report generator](../../../benchmarks/report_situ_one_pass.py)

The table averages the three initializations. The common BF16 evaluation changes all three low-precision components to BF16 on the learned weights. Rates include the optimizer and omit evaluation and the first 100 steps. Throughput here uses ordinary compiled training, without full-update replay. Each seed rotates trial order. Small timing differences in sequential learning runs have weaker evidence than the interleaved layer benchmark.

| Optimizer | Routed policy | Final loss | Accuracy % | BF16 loss | k targets/s | Peak allocated GiB |
|---|---|---:|---:|---:|---:|---:|
| adamw | dynamic | 1.00712 | 69.352 | 1.00529 | 528.2 | 2.096 |
| adamw | fused | 1.00566 | 69.451 | 1.00380 | 539.4 | 2.095 |
| adamw | mx_bank | 1.00626 | 69.375 | 1.00510 | 530.8 | 2.325 |
| muon | dynamic | 0.92960 | 71.516 | 0.92598 | 373.6 | 1.908 |
| muon | fused | 0.92780 | 71.616 | 0.92448 | 374.9 | 1.908 |
| muon | mx_bank | 0.92534 | 71.618 | 0.92249 | 391.0 | 2.140 |

Fused finished ahead of dynamic NVFP4 on loss in all six pairs, by 0.00146 under AdamW and 0.00179 under Muon on average. Against MX, the differences were −0.00060 and +0.00247. Accuracy under Muon was nearly identical, while MX processed about 4% more tokens per second there. This is a short three-seed screen. The data do not establish long-run equivalence. The [projection experience](../projection_direct/duration/README.md) shows why longer runs matter.

Across all recorded validation batches, the largest input magnitude was 6.375. The largest sampled weight magnitude was 0.08545. No sampled weight square exceeded the 4-grid limit or fell below the normal 6-grid minimum. These checks cannot exclude transient outliers during training or establish headroom on models with different normalization.

## Saving the gate/up weight-gradient operand in forward

[Square input pack](../../../benchmarks/situ_square_input.py) · [Benchmark](../../../benchmarks/compare_situ_square_input.py) · [Layout tests](../../../tests/test_situ_square_input.py) · [Screen](dual0.json)

A second prototype gathers X by expert and saves both orientations in the same CTA grid. A 16 × 16 scale is shared across tokens and channels. This removes the later decode and requantization and the associated gate/up dW rotation. We compared the 4/6 fit and the cheaper 6-only fit with the one-pass 1 × 16 scatter and an alternative that reads the original BF16 X in backward alongside gradient scale rounding. All keep MS-EDEN and stochastic scale rounding. Joined retains BF16 X for backward. Neither of these new gradient recipes was used in the 18 training runs.

| E32 D512, 8K | F µs | B µs | F+B µs | Output rel. L2 | Gate/up dW rel. L2 |
|---|---:|---:|---:|---:|---:|
| One-pass scatter | 65.15 | 151.13 | 216.32 | 24.43% | 26.18% |
| 16 × 16 shared, 4/6 | 79.00 | 136.14 | 215.09 | 26.25% | 26.04% |
| 16 × 16 shared, 6 only | 77.41 | 136.75 | 214.16 | 26.27% | 26.04% |
| Joined BF16 columns | 64.22 | 148.92 | 213.06 | 24.43% | 24.43% |

These are preliminary GPU 0 medians over three synthetic draws. The saved transpose moves almost all the backward saving to forward and increases output error. At 4K it shows the same pattern. The joined version keeps output, input gradient, down gradient, router gradient and RNG equal to one-pass scatter on all three draws. The independent tests verify packed transposes by decoding and comparing with gathered BF16 rows quantized outside the fused kernel.

At 8K, the paired confirmation on [GPU 0](colpair0.json) and [GPU 1](colpair1.json) gave 1.002× and 0.997× joint speed versus one-pass scatter. Treat the difference as noise. Joined gave 1.439× / 1.391× forward and 1.215× / 1.255× backward versus MX. Its appeal is lower synthetic gate gradient error at similar time. The current training evidence supports keeping the original scatter as the lead experiment.

## Reproduction

Use a fresh output directory and idle SM120 devices. Each worker targets one board. The reporter verifies schedule, shape and group consistency, reconstructs ratios from raw observations and checks matching seeds and trajectories for completeness.

```bash
out=$(mktemp -d)
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=4
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.probe_situ_reduce_loads "$out/read0.json" 0 3 6 5
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_situ_one_pass "$out/onepass0.json" 0 5
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_situ_one_pass "$out/onepass1.json" 3 6 1 --reverse
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_situ_one_pass "$out/oneconfirm0.json" 0 5 6 3 --confirm mixed_stream
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_situ_one_pass "$out/oneconfirm1.json" 3 6 5 0 --reverse --confirm mixed_stream
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_situ_one_pass "$out/train" adamw
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.train_situ_one_pass "$out/train" muon
python -m benchmarks.report_situ_one_pass "$out" --training
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_situ_square_input "$out/dual0.json" 0 5
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_situ_square_input "$out/colpair0.json" 0 --confirm joined
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_situ_square_input "$out/colpair1.json" 0 --confirm joined --reverse
python -m pytest -q tests/test_situ_one_pass.py tests/test_one_pass_report.py tests/test_situ_square_input.py
```
