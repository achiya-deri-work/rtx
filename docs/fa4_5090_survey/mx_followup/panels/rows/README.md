# Contiguous softmax statistics and wider query tiles

On two HOME RTX 5090s, the projected MXFP8 training step ran **1.0335×** as fast as the same schedule at `3b1dba3` by equal-weight geometric mean across 16 synthetic workloads. Eleven cases improved by over 1% in all four timing blocks. Causal GQA64 with ragged lengths around 2K was effectively flat. These are private schedule changes. Public attention defaults, precision choices and tuning budgets are unchanged.

## What changed

- Paired schedules 7 and 8 store the FP32 maximum, reciprocal denominator and decoded-dO correction as contiguous [heads, tokens]. One head reads neighboring token statistics in each backward iteration. Producers write the new layout directly. There is no transpose kernel or extra scratch. The stride is a runtime argument.
- On uniform causal D64 panels, schedule 8 consumes probabilities for dV immediately after encoding dS, before dQ and dK. Bidirectional uniform D64 keeps the previous order.
- For D128 with aligned K/V descriptors and a query bound of at least 1,024, schedule 8 processes 128 query rows with four warps. Most earlier cases processed 64 rows. The 8K MHA specialization previously used eight warps. At causal 512 the wider tile slowed forward in screening, so short bounds keep 64 rows.

## End-to-end results

Each graph covers RMSNorm, split-half RoPE, gain, Q/K and V packing, attention, output projection and their backward passes. Inputs, weights and upstream gradients are shared, with seed 1472. Times exclude graph setup, input projection, optimizer and host dispatch. A is schedule 8 from the parent and B is the revised schedule. [Raw samples](pairs.jsonl) follow ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four seconds between blocks. Each speedup is the median of 16 matched A/B ratios. The time columns show separate medians.

The [parent study](../README.md) defines the workloads. The prefixes b and c mean bidirectional and causal, m and g mean MHA and 4:1 GQA. Most batches contain 16 sequences. Long uses 8 × 4096, extreme uses 4 × 8192 and padded adds 16 independent slots to the image batch.

| Case | HOME GPU | Before µs | After µs | Speedup | Worst block |
|---|---:|---:|---:|---:|---:|
| b_m64_image | 0 | 1,233.5 | 1,202.3 | 1.0262 | 1.0238 |
| b_m128_ragged2k | 0 | 2,437.4 | 2,341.0 | 1.0407 | 1.0390 |
| c_m64_long | 0 | 2,356.0 | 2,158.0 | 1.0917 | 1.0906 |
| c_g128_2048 | 0 | 3,164.1 | 3,070.4 | 1.0306 | 1.0294 |
| b_m64_padded | 0 | 1,257.7 | 1,227.2 | 1.0276 | 1.0234 |
| b_m128_extreme | 0 | 14,104.4 | 13,507.8 | 1.0432 | 1.0409 |
| c_m64_512 | 0 | 232.3 | 224.0 | 1.0371 | 1.0303 |
| b_g64_mixed | 0 | 761.0 | 753.3 | 1.0080 | 1.0041 |
| c_g64_long | 1 | 2,219.7 | 2,019.3 | 1.0996 | 1.0983 |
| b_m64_1024 | 1 | 653.7 | 645.2 | 1.0115 | 1.0060 |
| b_g128_mixed | 1 | 1,653.1 | 1,600.2 | 1.0320 | 1.0298 |
| c_m128_extreme | 1 | 7,508.8 | 7,304.8 | 1.0274 | 1.0272 |
| b_m64_long | 1 | 3,581.1 | 3,556.4 | 1.0068 | 1.0026 |
| c_g64_ragged2k | 1 | 699.2 | 700.7 | 1.0029 | 0.9891 |
| c_m128_512 | 1 | 512.5 | 509.2 | 1.0058 | 1.0000 |
| b_g128_2048 | 1 | 4,403.4 | 4,185.1 | 1.0511 | 1.0505 |

Three fresh BF16 comparisons on GPU 1 used the same four-block protocol. Each baseline includes dense BF16 prologue and projection. FA2 uses the native Torch varlen implementation. FA4 uses the parent study's pinned CuTe source.

| Workload | × FA2 | × FA4 |
|---|---:|---:|
| [Bidirectional MHA64 packed images](b_m64_image.json) | 1.390 | 1.326 |
| [Causal GQA64 4K](c_g64_long.json) | 1.423 | 1.556 |
| [Bidirectional MHA128 ragged 2K](b_m128_ragged2k.json) | 1.347 | 1.335 |

## Counters and limits

[Counter exports](counters.json) and [native reports](profiles.tar.gz) cover one warmed replay per variant on GPU 1. The same Nsight Compute command as the parent study also collected `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` and DRAM read/write bytes. Use the interleaved comparisons above for timing.

- Packed image MHA64 backward global load sectors fell from 32.53M to 21.18M. L2 traffic fell from 2.17 to 1.84 GB.
- Causal GQA64 4K backward local load sectors fell from 27.69M to 2.13M and tensor activity rose from 24.1% to 28.8%. FP32 dQ still uses atomic updates.
- Ragged MHA128 forward tensor activity rose from 37.8% to 52.1%. Global load sectors fell from 2.71M to 1.70M. The wider tile incurred 15.06M local load and 6.09M local store sectors, up from zero. Register pressure remains a cost even though forward time fell from 378 to 295 µs in the capture.

[Screenings](screenings.txt.gz) use the parent study's ten marked phases and 11 warmed replays. Forward names encode query rows, warps, stages and square scale reuse. fnext reports only forward, total and seven relative errors. Backward flags 1, 2, 4, 8, 16 and 32 tested exponent calculation, scale-row selection, earlier dV, alternate traversal, earlier dP and later masking. Statistics flags 1 and 2 moved softmax state and correction respectively. Only the paired comparisons determine reported speedups.

## Numerics and integration

The wider tile can change FP32 reduction order. Across the 16 cases, the largest relative L2 difference from A over output, dQ, dK, dV, projection weight, affine and log gain was 0.000151. Against BF16 FA2, the largest increase in relative L2 was 0.0000383 on log gain. Absolute discrepancies from BF16 remain appreciable, reaching 5.37% on output, 6.67% on dQ and 18.29% on log gain. These one-step synthetic checks cannot establish convergence.

The main timings precede a dispatcher fix. Existing Inductor graphs for the old operator expected [tokens, heads]. The new registration takes a single paired flag and its fake implementation matches the selected layout. [Three repeats](repeat.jsonl) on GPU 1 confirmed the new registration. A final byte view for V lets Torch check input mutation without FP8 allclose, matching Q and K. No GPU arithmetic or launches changed. [Final checks](final.jsonl) on GPU 1 gave 1.0181× on packed images and 1.0041× on ragged causal GQA64. [Validation](validation.txt.gz) passed 299 tests, with one 36-SM-only skip. The suite includes compiled forward and backward, opcheck, changing offsets on graph replay, projection scratch initialization and FP32 comparisons.

## Reproduce

Run at this revision with the parent commit available, Torch 2.14.1+cu132 and Triton 3.8.0. Set FA4 to the pinned checkout described in the parent study. Run the first two GPU commands separately on the indicated idle devices.

```bash
study=docs/fa4_5090_survey/mx_followup/panels
export PYTHONPATH=.:benchmarks:$study/rows
CUDA_VISIBLE_DEVICES=0 python -m compare b_m64_image b_m128_ragged2k c_m64_long c_g128_2048 b_m64_padded b_m128_extreme c_m64_512 b_g64_mixed
CUDA_VISIBLE_DEVICES=1 python -m compare c_g64_long b_m64_1024 b_g128_mixed c_m128_extreme b_m64_long c_g64_ragged2k c_m128_512 b_g128_2048
python -m survey_mxfp8_training compare b_m64_image --schedule 8 --fa4-source "$FA4"
python -m pytest -q -rs tests/test_qk_*.py tests/test_fa4_attention.py
python "$study/verify.py"
```
