# Projected MXFP8 training across masks, head widths and packing

The [latest measurements](rows/README.md) cover head-major statistics, causal D64 backward and wider D128 forward tiles. The [D128 follow-up](followup/README.md) covers the preceding dV scheduling change at `3b1dba3`.

17 December 2026, working tree based on `a91f183`. The private square training path reached **1.282× the faster of FA2 and FA4** by equal-weight geometric mean across 22 cases on two HOME RTX 5090s. All 22 paired medians reached 1.20×. In 21 cases every external block did too. The remaining case was causal MHA128 at 512 with a low block of 1.1976×. Its second-card repeat had a minimum of 1.2030×. Treat that margin as borderline.

This is a sample of packed self-attention training. The sampling covers all eight mask, head layout and head width combinations, then emphasizes long, uneven and image-shaped batches. No production frequency distribution is available to assign a percentage of real workloads covered. Timings exclude input projection, model, optimizer, compile and dispatch. Activations and gradients are synthetic. No public default changed.

## What limited performance

The [Nsight Systems trace](kernel_cuda_gpu_kern_sum.csv) of bidirectional ragged GQA64 had 28 kernel instances, with 1,298.7 µs of GPU kernel work in a 1,305.9 µs span. Backward took 63.7%, forward 14.4% and V packing 0.4%. The [API trace](kernel_cuda_api_sum.csv) shows a single graph launch and the measurement boundary. There was little host idle time to reclaim inside this replay. The 13 baseline phase profiles put attention backward at 29–68% of the sum of phase medians. Short sequences shifted cost to the three BF16 projection products and prologue gradients.

1. **D128 backward reuse.** At ragged MHA128 the old schedule interleaved panels across all sequences. Processing two sequences together reduced DRAM throughput from 71.0% to 16.1% of peak while tensor pipe activity rose from 16.8% to 29.0% of active cycles. L2 traffic stayed near 3.33 GB. The data support better cache reuse. The optimized kernel uses one sequence for long panels and four for short uniform causal batches. Consecutive panels alternate direction on long bidirectional ragged batches to spread dQ updates.
2. **D64 backward work per warp.** With two warps and a 32-query by 64-key tile, the kernel reduces the absolute maxima of two 32×32 score gradient squares directly in KV-major order. This extends the encoder technique to causal MHA and both GQA masks. Ragged GQA64 tensor activity rose from 19.5% to 26.9% even though occupancy fell from 16.1% to 14.3% and local traffic rose from zero to 746,496 sectors each way. Selecting by spill count alone would have missed this improvement.
3. **GQA128 partial gradients.** Accumulating directly into FP32 buffers with two KV heads cuts K/V scratch by 75% compared with eight per-query-head partials. At causal 1K that saves 96 MiB. Finishing the gradients took 74 → 14 µs, with 12 µs added for zeroing. Backward local load sectors dropped from 3,538,944 to 557,056 and store sectors from 1,441,792 to 32,768 with the combined panel changes. Compact accumulation adds atomics. dQ stays FP32.
4. **Forward scale traffic.** D128 forward now loads one code per square for Q, K and V, expanding the code for the tensor operations. At ragged MHA128, forward L2 traffic fell from 1.16 to 1.04 GB and local loads and stores fell from 373,248 sectors each to zero. D64 uses two warps with the existing TMA path. The denominator, order of key tiles and probability encoding stay unchanged.
5. **Prologue reduction overhead.** Q and K now share a backward launch, invertibility check and parameter reduction even with different head counts. Causal GQA64 at 512 fell from 51 to 27 µs for this phase. Small MHA128 inputs use eight rows per program for more independent tiles. Learnable RoPE, explicit prologue tuning and saved-input mode retain separate branches.

Counter deltas describe the combined before/after kernels. Tensor pipe activity is a hardware counter, not a fraction of theoretical useful FLOPs. No reliable DRAM byte counters were returned. Phase times below use medians of external events inside the graph. They are diagnostic and can differ from uninstrumented end-to-end ratios. The baseline phase run used GPU 0 and the post run GPU 1 for these six rows. Hardware counter runs used GPU 1 then GPU 0. Each speed comparison further below used the same physical GPU for both arms.

| Workload | Forward µs | Backward µs | Prologue backward µs |
|---|---:|---:|---:|
| Causal MHA64 1K | 74 → 59 | 303 → 203 | 88 → 57 |
| Bidi GQA64 ragged | 188 → 146 | 852 → 615 | 84 → 51 |
| Causal GQA64 512 | 27 → 21 | 78 → 74 | 51 → 27 |
| Bidi MHA128 ragged | 399 → 344 | 2,060 → 1,098 | 225 → 186 |
| Causal GQA128 1K | 127 → 121 | 539 → 397 | 137 → 104 |
| Bidi GQA128 2K | 844 → 740 | 4,051 → 2,391 | 237 → 229 |

The largest remaining costs are the FP32 atomic dQ traffic and work inside attention backward at long lengths, plus BF16 projection at short lengths. Atomic sector counts include other reductions and do not isolate contention. The fused dO projection already measured 83–94% tensor activity across four captures.

## End-to-end results

The benchmark includes Q/K RMSNorm, split-half RoPE, gain, packing, attention, output projection and all their gradients. The external controls have dense BF16 prologues. All arms use the same inputs, weights, RoPE and upstream gradient. Speedup is control time divided by schedule 8 time. RTX µs is the candidate median in the schedule 6 comparison. The worst block is the minimum of eight external block medians.

Schedule 6 is the earlier algorithm with shape guards expanded for comparison. This understates the quality of the previous bidirectional MHA64 implementation, where schedule 7 was already available for narrower shapes. Schedule 8 reuses that implementation for this family. The 1.212× mean vs schedule 6 is an algorithm comparison. Several rows were previously unavailable through the private interface.

Case names use b for bidirectional, c for causal, m for 8:8 MHA, and g for 8:2 GQA. Numbers after m/g give head width. Most runs pack 16 sequences. Long and extreme are 8 × 4,096 and 4 × 8,192. Mixed spans 512–1,536, skew 1–2,047 and ragged2k 512–2,048. Padded uses the image profile with five extra tokens per image followed by fifteen 48-token segments and one empty slot. Outlier is one length of 4,095 and fifteen lengths of 513. Padding segments count as separate sequences and their computation is timed.

| Workload | RTX µs | × schedule 6 | × FA2 | × FA4 | Worst block |
|---|---:|---:|---:|---:|---:|
| b_g128_2048 | 4,459.1 | 1.402 | 1.355 | 1.442 | 1.352 |
| b_g128_mixed | 1,662.7 | 1.271 | 1.263 | 1.281 | 1.262 |
| b_g64_1024 | 668.4 | 1.262 | 1.318 | 1.379 | 1.313 |
| b_g64_ragged2k | 1,062.3 | 1.260 | 1.288 | 1.298 | 1.284 |
| b_m128_1024 | 1,551.7 | 1.045 | 1.306 | 1.289 | 1.286 |
| b_m128_extreme | 13,990.4 | 1.044 | 1.372 | 1.362 | 1.352 |
| b_m128_ragged2k | 2,327.0 | 1.437 | 1.291 | 1.282 | 1.281 |
| b_m64_outlier | 775.4 | 1.480 | 1.471 | 1.209 | 1.205 |
| b_m64_padded | 1,249.0 | 1.450 | 1.332 | 1.260 | 1.258 |
| c_g128_1024 | 1,179.0 | 1.175 | 1.269 | 1.323 | 1.268 |
| c_g128_long | 4,603.7 | 1.195 | 1.342 | 1.363 | 1.341 |
| c_g128_ragged2k | 1,674.9 | 1.215 | 1.279 | 1.362 | 1.274 |
| c_g64_512 | 219.6 | 1.121 | 1.229 | 1.220 | 1.218 |
| c_g64_long | 2,334.1 | 1.176 | 1.279 | 1.398 | 1.277 |
| c_g64_ragged2k | 734.0 | 1.162 | 1.330 | 1.409 | 1.324 |
| c_m128_1024 | 1,223.9 | 1.024 | 1.259 | 1.263 | 1.254 |
| c_m128_2048 | 3,173.2 | 1.150 | 1.288 | 1.278 | 1.275 |
| c_m128_512 | 531.3 | 1.089 | 1.225 | 1.206 | 1.198 |
| c_m128_extreme | 7,896.3 | 1.040 | 1.343 | 1.312 | 1.308 |
| c_m64_1024 | 512.6 | 1.256 | 1.281 | 1.280 | 1.274 |
| c_m64_2048 | 1,475.8 | 1.308 | 1.275 | 1.278 | 1.274 |
| c_m64_skew | 763.6 | 1.249 | 1.274 | 1.259 | 1.252 |

### Borderline shapes and confirmations

The first pass put the outlier at 1.192× FA4 and causal MHA128 512 at 1.170× FA4. The final changes adjusted the traversal of long ragged panels and the short D128 pipeline and prologue. The table replaces only these two rows with their revised runs. Both revisions ran on GPU 0. Confirmation on GPU 1 gave 1.222× and 1.209× against the faster external reference, respectively. The other primary D64 runs used GPU 0 and D128 runs GPU 1. No lower-precision dQ scratch or changed tolerance was used.

### Public path checks

These are direct paired comparisons with the public RTX BF16 and Q/K-only MXFP8 paths. Their numerical recipes differ from the private six-product experiment. Live allocation was constant at all four round boundaries for each comparison.

| Workload | × public BF16 | × public Q/K MXFP8 |
|---|---:|---:|
| Bidi MHA64 image | 1.300 | 1.991 |
| Bidi GQA64 ragged | 1.299 | 2.152 |
| Causal GQA128 1K | 1.324 | 1.743 |
| Causal MHA128 2K | 1.277 | 1.368 |

## Correctness and scope

Across the 22 final rows, output and projection dW matched schedule 6 exactly. The maximum relative L2 gradient change was 4.994e-5, below the 0.001 scheduling gate. Relative L2 is the norm of the difference divided by the reference norm. Against the two BF16 references the worst observed differences were 5.37% output, 6.66% dQ, 6.62% dK, 5.38% dV, 5.39% dW, 8.74% affine and 18.30% gain. Those reflect the MX arithmetic and vary by seed. This test establishes neither real-loss convergence nor optimizer equivalence.

[125 GPU and host tests passed](validation.txt). [New tests](../../../../tests/test_qk_mxfp8_panels.py) compare every derivative to dense FP32 on odd batches with empty sequences, noncontiguous dY and loose bounds. They check changing offsets inside one CUDA graph for 32 segments, plus compiled GQA128 with both masks. The largest PyTorch live allocation recorded during the four-arm comparisons was 1,686 MiB. This includes the comparison graphs. Each timing case reused fixed offsets. There is no full detector or changing-loader throughput measurement.

The [private training helper](../../../flash_attention.md#projected-mxfp8-self-attention-experiment) now supplies the same schedule and self-attention offsets to the prologue and attention. The private guard allows 1–64 segments, nonempty total, and bounds up to 8,192, with no minimum fill requirement. The caller supplies valid monotonic int32 cumulative lengths and an upper bound. The [offline tuner](../../../../rtx/autotune/mxfp8_attention.py) tries schedule 8 first for the expanded layouts and keeps 7 first for bidi MHA64. Exact length tuples remain distinct cache keys. Timing is an explicit offline operation. The private interface is independent of public BF16 dispatch. Other head counts, cross-attention, decode, laptop performance and typical deployment frequencies remain open.

## Evidence and reproduction

[Raw timings](gpu.json) contain baseline and post event profiles, comp for the original matrix, refine for the revised pair, repeat for the second-card checks and public for the public arms. Each comparison uses ABBABAAB, BAABABBA, BAABABBA, ABBABAAB in order with four seconds idle between rounds. The controls reverse order in the middle rounds. Each ratio is the median of 16 paired observations matched by occurrence within a block. [Verification](verify.py) recomputes those ratios, checks backend pins, gaps and error ceilings, and prints the table. Use [environment details](doctor.json), [counter exports](counters.json) and [native Nsight files](nsight.tar.gz) for the four counter pairs. The Nsight Python package was absent. The native CLI captured only the warmed replay with no clock locking or cache flush.

[Screenings](screenings.txt) record exploratory medians from 11 marked replays after four discarded warmups. Each line lists case, configuration, ten phase medians in execution order, marked total in µs and maximum relative L2 change from the control. Phase order is prologue, V packing, attention forward, projection, dW, dO and delta, scratch initialization, attention backward, KV finish, prologue backward. sw64/sw128 varied KV rows, backward warps/stages, query rows and forward warps/stages. curr added paired reductions. scale128 varied code reuse (0 original, 1 QK, 2 QKV), query tile and warps. groups varied sequences per group and alternation. prop varied derivative rows, backward warps and forward warps. small/shift varied group, traversal and pipeline depth. Traversal 0 was ordinary, 1 alternated and larger values rotated by a panel-dependent offset. These are selection diagnostics. The paired full-path measurements determine the reported performance.

The original measurement hashes are in [measurement.sha256](measurement.sha256). The verification command below uses the consolidated source snapshot. Run from the checkout root with Torch 2.14.1+cu132, Triton 3.8.0 and FA4 at `064643897f27c3d7b2058743d9e4dbdbf0d66325`. Set FA4 to the root containing flash_attn/cute. Select one idle GPU per process. Replace the case below by any row in the table. Use schedule 6 then 8 for matched phase and counter captures, and 7 for baseline bidi MHA64.

```bash
export PYTHONPATH=.:benchmarks
study=docs/fa4_5090_survey/mx_followup/panels
sha256sum -c --quiet "$study/sources.sha256"
python "$study/verify.py"
python -m pytest -q tests/test_qk_mxfp8_*.py
python -m survey_mxfp8_training profile b_g64_ragged2k --schedule 8
python -m survey_mxfp8_training compare b_g64_ragged2k --schedule 8 --fa4-source "$FA4"
python -m survey_mxfp8_training public b_g64_ragged2k --schedule 8
nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop --sample=none --cpuctxsw=none -o graph python -m survey_mxfp8_training trace b_g64_ragged2k --schedule 6
ncu --profile-from-start off --clock-control none --cache-control none --kernel-name 'regex:packed_backward|packed_forward|_projection_dgrad' --metrics gpu__time_duration.sum,sm__warps_active.avg.pct_of_peak_sustained_active,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,lts__t_bytes.sum,lts__t_sectors_op_atom.sum,lts__t_sectors_op_red.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum,launch__registers_per_thread,launch__shared_mem_per_block,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed --csv --page raw -o panels python -m survey_mxfp8_training trace b_g64_ragged2k --schedule 8
```
