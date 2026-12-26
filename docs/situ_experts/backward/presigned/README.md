# Applying RHT16 signs before the routed transpose

The same NVFP4 backward schedule ran **1.9–4.9% faster** on eight H128 workloads.
Six reached 1.35× the fused MXFP8 backward throughput. D512 at 4K and 8K
still misses. With 128 experts and only 256 slots per expert, backward is
fast but forward takes about 15% longer than the baseline.

## What changed

For the token-axis signed Hadamard transform the sign belongs to the slot
within the 128-row tile. A thread reading eight neighboring elements can
use it once before transposing. For BF16 gradients, XOR both sign bits
in each packed word, preserving the signed zeros for padding. For packed X
and weighted Z, negate the decode factor. In both the paired derivative and
the fused grouped GEMM epilogue, sign only the copy destined for dW.
The dX copy keeps its own transform. Random draws, the butterfly order,
MS-EDEN correction and stochastic rounding are unchanged.

The hidden-gradient RHT16 tuner uses revision 11. Square weight reuse
remains opt-in. See the [previous numerical study](../square/README.md)
for its error on outlier weights. This optimization does not address that
difference from MXFP8.

## Full routed graphs on RTX 5090

[Measurements and fixed schedules](timings.json) use shuffled assignments,
BF16 input and weights, top-k expansion and token combine. Both arms charge
current maxima, NVFP4 forward, all operand preparation and four gradients.
The MX arm uses fused MXFP8 backward. The NV arm uses square weights,
RHT16 and hidden route gradients. Router decisions, shared experts and
optimizer time are outside these graphs.

Each speedup is control time divided by candidate time. The first pair
holds the NV schedule fixed and changes only sign placement. The range
shows its four backward group ratios. The other pair compares the new NV
path against MX. B times in microseconds are pooled medians for that pair.

| Local tokens | D | Experts × slots | k | B vs prior NV | Range | NV B µs | MX B µs | F vs MX | B vs MX | F+B vs MX |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 512 | 32 × 512 | 4 | 1.041× | 1.040–1.044 | 92.7 | 84.1 | 1.189× | 0.907× | 1.012× |
| 4,096 | 1024 | 64 × 512 | 8 | 1.031× | 1.024–1.040 | 260.5 | 426.0 | 0.998× | 1.640× | 1.380× |
| 7,680 | 768 | 36 × 1280 | 6 | 1.033× | 1.028–1.038 | 277.0 | 424.0 | 1.054× | 1.534× | 1.367× |
| 8,192 | 512 | 32 × 1024 | 4 | 1.049× | 1.048–1.050 | 158.6 | 183.4 | 1.088× | 1.155× | 1.132× |
| 8,192 | 768 | 128 × 256 | 4 | 1.032× | 1.032–1.036 | 254.6 | 431.7 | 0.871× | 1.704× | 1.306× |
| 8,192 | 1024 | 64 × 1024 | 8 | 1.031× | 1.028–1.040 | 454.3 | 836.1 | 0.989× | 1.840× | 1.481× |
| 12,288 | 768 | 36 × 2048 | 6 | 1.028× | 1.021–1.033 | 426.7 | 768.7 | 1.023× | 1.804× | 1.514× |
| 32,768 | 512 | 32 × 4096 | 4 | 1.019× | 1.013–1.023 | 613.4 | 1135.1 | 1.049× | 1.851× | 1.556× |

Torch 2.15.0+cu132 and CuTe DSL 4.9. Each pair ran on GPU 1 with seed 711
and the first schedule for its shape. Each of 16 samples per arm averages
16 compiled CUDA graph replays. Orders after warmup were ABBABAAB,
BAABABBA, BAABABBA, ABBABAAB with four seconds between groups. Each
reported ratio inverts the median of the four candidate/control ratios
of within-group medians. Differences near 1% are inconclusive.

The output, dX, dGate/up, dDown and dRoute were finite and exactly equal
to the previous NV kernels on three replays with matched RNG, including
refreshed inputs and partially zero gradients. The row-scaled 4K and 8K
D512 plans passed the same checks. The two SiTU test suites passed
158 cases and Compute Sanitizer memcheck passed 10 targeted cases with
zero errors. No new convergence run was needed to check sign placement.

## What limits backward

[Pre-change profiles](profiles.json) use 12 Nsight Systems graph replays
per case on the two 5090s. Nsight Compute counters on GPU 0 cover the NV
cases at D512/4K, D512/8K and D768/8K with 128 experts. Clock and cache
control were disabled. Timelines supply times and a separate replay supplies
counters. The report checks kernel identity, grid, block, registers and
schedule before joining. At 256 slots the short names for dX and gate/up
dW are indistinguishable, so the report labels both as ambiguous.

| D512, 8K tokens | µs | DRAM % | SM % | Tensor % |
|---|---:|---:|---:|---:|
| Gradient cast and row pack | 18.0 | 79.7 | 22.2 | 0 |
| Gradient gather and transpose | 19.4 | 20.1 | 48.6 | 0 |
| Paired derivatives and route dot | 24.6 | 62.2 | 35.8 | 0 |
| X and scales | 20.6 | 27.6 | 70.7 | 0 |
| dX GEMM | 15.3 | 31.2 | 25.6 | 25.6 |
| Gate/up dW | 9.9 | 60.1 | 33.5 | 33.5 |
| dX combine | 6.9 | 85.6 | 7.3 | 0 |

At 8K the measured B times leave about 23 µs to remove for 1.35×.
Even halving dX and gate/up dW together would save only about 13 µs
at the pre-change times. At 4K the gap is about 30 µs and the entire
fused adjoint takes 21.6 µs. Both require savings across stages.

## Experiments

[Screening data](screens.json) uses the same shape indices as the timings.
The initial graph screens ran without cooling gaps. In f0/f1, variant 4
moves signs to the operand loads. Bits 1 and 2 change gather fusion and
order. Bits 8 and 16 select paired or fused derivatives. In s0/s1 the
control is variant 4 and bit 32 signs the derivative too. Bits 64, 128,
256 and 512 test bank mapping, K256 dX, a more even persistent grid
and larger epilogue tiles. No extra bank or grid policy was promoted.

The isolated g2/g3 results list E, M, N, K and whether the product is dX.
Variants 8, 32 and 40 try the even grid, K256 and both together. Others
vary epilogue size, staging and traversal. Gains up to 12% on isolated
dX were much smaller in routed graphs. Keeping FP32 gradients for the
gather instead of staging BF16 lost on six of seven isolated tests.
Even at 32K where it won in isolation, full backward fell to 0.914×.

The search ran 12 trials on each of the two D512 misses and the sparse
128-expert shape. All 36 passed the tuning checks. At D512/8K the tuner
kept the initial plan. For the other two it picked paired derivatives
with a packed gather. Fresh compiled comparisons against the initial
schedule showed 0.994× and 0.997× combined for D512/4K and E128/8K
respectively. Changing just dX to K256 yielded 1.001×, 1.006× and 0.998×
combined for D512/4K, D512/8K and E128/8K. These remain tuner choices.
Neither change improved sparse forward. For that case the next comparison
should isolate square weight packing from the forward GEMMs.

## Replay the MX comparison

From the repository root, run the following on one available SM120 GPU.

```bash
python -m benchmarks.compare_situ_experts /tmp/situ-replay.json \
  --plans docs/situ_experts/backward/presigned/timings.json --plan-shapes \
  --square-weights --rotation-size 16 --route-gradient hidden --control fused_mx --replays 16
```

This reuses the schedules. The old-kernel comparison used a separate
pre-change source snapshot with identical schedules. The benchmark's
`previous_adjoint` CLI option compares derivative schedules instead.
