# Zero-safe MS-EDEN in the paired H128 derivative

**At 8,192 tokens, E32 backward improved by 0.64–2.23% on the two HOME 5090s.** It now reaches 1.221–1.244× full MXFP8. The 4,096-token result is near parity with MXFP8. Neither workload reaches 1.35×, so [coverage](../coverage.csv) stays at 22/30.

[GPU 0](adj0.json) · [GPU 1](adj1.json) · [Timing distributions](../scorecard.csv) · [Benchmark](../../../benchmarks/compare_situ_paired_fma.py) · [Correctness tests](../../../tests/test_situ_overlap.py)

## Full layer

Dynamic square-weight NVFP4 training on SM120, Torch 2.15.0+cu132, CuTe DSL 4.9. Both schedules use E32, top four, D512, H128, RHT16 and the same [joint packing and scatter](../joint_scatter/README.md). The 4K schedule uses the register gate. The 8K schedule uses the TMA gate. Both include packing, both projections, FP32 combine and all four gradients. Assignment is held fixed. Router, shared expert, optimizer and tuning time are outside this comparison.

| Local tokens | GPU | Prior → corrected backward µs | B vs prior | F+B vs prior | F vs MX | B vs MX | F+B vs MX |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 0 | 86.08 → 85.84 | 1.0040× | 1.0042× | 1.151× | 1.005× | 1.057× |
| 4,096 | 1 | 83.19 → 82.11 | 1.0129× | 1.0095× | 1.136× | 1.006× | 1.054× |
| 8,192 | 0 | 151.48 → 148.24 | 1.0223× | 1.0165× | 1.256× | 1.221× | 1.233× |
| 8,192 | 1 | 145.36 → 144.67 | 1.0064× | 1.0037× | 1.252× | 1.244× | 1.246× |

The prior NVFP4 arm uses `paired_wide`. The new arm uses `paired_fma`. The top-level MX comparison uses full MXFP8. In the nested `incumbent` and stress comparisons, the code uses the label `mx` for the prior NVFP4 arm. Forward implementation is unchanged. The corrected schedule won 15/16 backward groups and 16/16 joint groups. One 4K group was slower by 0.11%. The ordinary gains are small, especially at 4K.

Each observation averages 12 consecutive compiled forward and backward graph pairs. Each comparison uses ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps. GPU 1 reverses graph capture, shape and comparison order. Values in µs are pooled medians. Each ratio is the reciprocal median of per-group candidate/control time ratios. The initial workers finished one shape each before CuTe encountered a source formatting change during compilation of the next shape. Each missing shape was completed in a fresh worker. All four results have all timing groups.

## Zero sensitivity

One zero used to make the reciprocal guard reject a full group, taking the division fallback. With divergent warps this also cost neighboring groups time. The two synthetic stress cases independently zero every fifth upstream gradient row or every seventh output row of the gate/up weights. All ratios here compare backward only against `paired_wide`.

| Tokens | GPU | Ordinary | Zero dY rows | Zero weight rows |
|---|---:|---:|---:|---:|
| 4,096 | 0 | 1.0040× | 1.0792× | 1.2117× |
| 4,096 | 1 | 1.0129× | 1.0868× | 1.2176× |
| 8,192 | 0 | 1.0223× | 1.0850× | 1.1936× |
| 8,192 | 1 | 1.0064× | 1.0682× | 1.1802× |

Those stress cases exercise a branch. They do not measure how often real training encounters these inputs. Only ordinary data contributes to the scorecard.

## Implementation and checks

- [CorrectedDerivative](../../../rtx/kernels/situ_eden_adjoint.py) uses the [previously tested reciprocal and divide-by-25 helpers](../fma_panels/README.md) in the derivative, preserving separate derivative factors and FP32 arithmetic.
- In [wide MS-EDEN](../../../rtx/kernels/situ_eden.py), decrement the absolute FP32 bit pattern as an unsigned integer before reducing the minimum. Both signed zeros wrap to the largest integer. Tiny nonzero values still take the original fallback. An all-zero group uses the original safe denominator of one. The residual is computed as q times the denominator minus x, then subtracted in a second FMA to preserve negative zero. The original scale and stochastic rounding sequence are unchanged.
- Each comparison checked three changing input draws per condition with matched RNG. Output, dX, both dW tensors, route gradients and final CUDA RNG state matched byte for byte. The ordinary FP32 oracle check saw a minimum cosine of 0.9647 for the candidate. Direct tests compare the two packed gradient layouts, BF16 scales and route gradients with both load widths, tiny values, mixed signed zeros, ordinary and all-zero inputs. There is no new convergence claim.
- The [expert tuner](../../../rtx/autotune/situ_experts.py) exposes the choice in revision 25 for the dynamic square search with joint scatter. On short pools it retains the corresponding wide control. Both [eight-trial searches](tune.json) on GPU 1 selected the corrected schedule, all 16 trials succeeded and repeated calls preserved CUDA RNG. A [fresh process](reload.json) recovered the same schedules with unchanged trial journals. The two winning margins in the tuner were only about 0.22%. Use the held-out comparisons for performance.

The two GPU regression suites passed 264 and 41 tests respectively. The [scatter tests](../../../tests/test_situ_scatter_dy.py) cover the compiled BF16 cast and eager partial gradients. The [L2 cache experiment](cache/README.md) is a separate prototype and contributes no scorecard rows.

## Reproduction

Run the two comparisons on separate idle GPUs. Run tuning and tests after the corresponding timing jobs finish. To recover earlier runtime hashes in a scratch copy, apply [this reverse patch](before_derivative.patch) before the previous study's patch.

```bash
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_situ_paired_fma "$out/adj0.json" 0 5
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_situ_paired_fma "$out/adj1.json" 5 0 --reverse
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.probe_situ_partner_tile "$out/tune.json" 0 5 --first-hit
CUDA_VISIBLE_DEVICES=0 python -m pytest -q tests/test_situ_overlap.py tests/test_situ_experts.py tests/test_situ_square.py tests/test_situ_eden.py tests/test_situ_joined.py tests/test_nvfp4_goal.py
CUDA_VISIBLE_DEVICES=1 python -m pytest -q tests/test_situ_scatter_dy.py tests/test_situ_step.py tests/test_eden_banks.py
python -m benchmarks.score_nvfp4_goal
```
