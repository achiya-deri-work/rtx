# D128 backward scheduling after consolidation

The [parent sweep](../README.md) compared schedule 8 with schedule 6 and BF16 references. Here both sides use schedule 8. The control is the consolidated kernel in `115fc58`. All ten uniform D128 cases improved in paired medians, with **1.0135×** equal-weight geometric mean speedup. Results below 1% have little margin. No additional FA2/FA4 speedup is inferred from these measurements.

For complete uniform batches starting at 2,048 tokens, compute dV immediately after encoding dS. This consumes the probability fragment before the two dS products. At 4,096 and above, alternate neighboring panels' traversal directions so that they start at opposite ends of the FP32 dQ buffer. The 8K path already alternated. The changes apply only to the optimized D128 backward. Forward, D64, ragged attention and the precision policy stay unchanged.

The [paired samples](pairs.jsonl) are warmed CUDA graphs on two HOME RTX 5090s, 17 December 2026. The first four rows ran on GPU 0 and the remainder on GPU 1. The [driver](compare.py) substitutes the original Triton kernel for the control graph only. The two graphs use the same inputs, seed, projection, prologue and gradient. Three four-second pauses separate ABBABAAB, BAABABBA, BAABABBA and ABBABAAB. The reported speedup is the median of 16 matched ratios. All block medians favored the new schedule. Output and projection dW matched exactly. The largest relative L2 gradient difference was 0.000105 against a 0.001 limit. Live allocations were stable at round boundaries.

| Case | Before µs | After µs | Speedup | Worst block |
|---|---:|---:|---:|---:|
| c_m128_extreme | 8197.2 | 7965.2 | 1.0295 | 1.0273 |
| b_m128_long | 8137.1 | 7958.2 | 1.0225 | 1.0216 |
| c_g128_2048 | 3207.8 | 3168.7 | 1.0119 | 1.0087 |
| b_g128_long | 7946.1 | 7858.3 | 1.0113 | 1.0105 |
| b_m128_extreme | 13608.6 | 13400.7 | 1.0123 | 1.0103 |
| c_g128_long | 4585.5 | 4518.4 | 1.0145 | 1.0128 |
| c_m128_long | 4694.0 | 4666.9 | 1.0052 | 1.0039 |
| b_g128_2048 | 4445.4 | 4401.3 | 1.0098 | 1.0078 |
| b_m128_2048 | 4582.6 | 4555.2 | 1.0049 | 1.0042 |
| c_m128_2048 | 3168.3 | 3122.1 | 1.014 | 1.012 |

## Profiling and discarded experiments

[Hardware counters](counters.json) and [Nsight reports](profiles.tar.gz) are from GPU 1 using the parent capture command filtered to packed_backward. At 4K bidirectional MHA, local load sectors fell from 8,388,608 to 131,072 and tensor pipe activity rose from 28.31% to 29.89%. At 8K causal MHA, tensor activity rose from 27.38% to 29.03%, but local store sectors increased from 65,536 to 8,454,144. L2 reduction sectors were unchanged in both cases. The change improves scheduling without removing FP32 atomics.

[Screening medians](screenings.txt.gz) use the parent phase order followed by total time and maximum relative L2 error. The same marked graph protocol measured a control before and after each group. These short screens informed selection, with full interleaved results above.

- wide doubled the KV tile to 128 rows with 4 or 8 warps and 1 or 2 stages. Every workload slowed. At causal 8K MHA, backward increased from about 5.3 ms to over 14 ms.
- proj varied projection dO rows, K tile, warps and pipeline stages. ep varied row grouping and moved the output load (bit 0) or scratch clear (bit 1) ahead of GEMM. Neither screen showed a consistent improvement for the short cases. The existing fused projection stays in place.
- oc/ob tested panel order. The first field groups heads, the second selects forward, reverse, alternating or rotating query order (1–4), and the third selects early dV. dc/db varied the position of dV within the loop. Zero retains the original choice. Position 1 consumes P after dS encoding, 2 after dS evaluation, 3 before dP, and 4 after the maximum reduction.

The consolidated helper was also checked directly against both BF16 references on a [padded image batch](b_m64_padded.json) and [causal 1K GQA128](c_g128_1024.json). Those checks preceded the scheduling change and exercise unchanged shapes.

The final isolated source run passed 291 tests on HOME GPU 0. One test requires the 36-SM scheduler and skipped on this 170-SM device. The [test log](validation.txt.gz) includes warnings.

## Reproduce from the checkout root

```bash
work=$(mktemp -d)
git show 115fc58:rtx/kernels/qk_mxfp8_packed.py > "$work/before.py"
export PYTHONPATH=.:benchmarks:docs/fa4_5090_survey/mx_followup/panels/followup
python -m compare "$work/before.py" c_m128_extreme b_m128_long c_g128_2048 b_g128_long
python -m compare "$work/before.py" b_m128_extreme c_g128_long c_m128_long b_g128_2048 b_m128_2048 c_m128_2048
python -m pytest -q -rs tests/test_qk_*.py tests/test_fa4_attention.py
```
