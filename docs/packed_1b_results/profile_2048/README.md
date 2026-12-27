# 1B encoder at 2,048 tokens per expert

[Explore the profile](index.html) · [65 operations](operations.csv) · [Kernel shapes and resources](kernels.csv) · [Timings and validation history](evidence.json.gz)

**[Optimization follow-up](optimized/README.md)** covers fused routing, joint QKV gradients, narrower expert scratch and the new attention backward schedule. The study below describes the original control.

**One 51,200-token update took 225.66 ms on the original RTX 5090.** A second board showed a 10.3% throughput gain from changing only the router's price calculation. The most expensive single operation was a column quantile over 100 strided columns.

## What ran

The bidirectional TinyStories masked-byte encoder has 1,004,642,008 parameters, 98,672,344 active per token, 12 layers, width 1,024 and 16 heads of width 64. Each layer has 100 routed experts and one shared expert, all with 256 SiTU hidden units. The exact schedule takes 100 complete sequences of 512 bytes in one forward, one backward and one optimizer update. Top-4 routing produces 204,800 assignments, exactly 2,048 per expert, without padding or gradient accumulation. Each update has 7,700 prediction targets.

The original run splits only the MXFP8 attention calculation, including QK normalization and FP32 RoPE, into 50 + 50 sequences to fit the 64-sequence limit. Both projections see all 51,200 tokens. Sinkhorn operates per sequence. Quantile balancing (QB) and quota repair operate across a single pool. The NVFP4 linears and SiTU experts use optimizer-prepared weights, with dual packing in the QKV RMSNorm producer and separate FFN pre-norm. Muon uses per-head QKV, delayed expert publication, FP32 optimizer states, AdamW for the remaining parameters, LR 0.0003, decay 0.01 and global gradient clipping at 1.

The replay restored model, optimizer and RNG at update 2,499 (127,948,800 tokens), verified data and initialization hashes and reused the original tuning choices. It ran the compiled full training graph and captured optimizer on the continuation data. Initial validation loss 0.109278 and accuracy 96.7435% matched the original. The first live graph, trace and counter replay agreed on the 12-layer assignment digest, training loss 0.0751472 and accuracy 97.3506%. Later updates can diverge in low precision.

## Elapsed time and memory

On GPU 1 the 140 measured updates after 10 warmup updates averaged 226.89k tokens/s. Median, p95 and p99 update times were 225.62, 226.43 and 226.51 ms. CUDA events measured 185.69 ms for forward and backward and 39.92 ms for the optimizer. The loop includes copying inputs from device-resident data and reading back metrics. Validation, checkpointing, compilation and capture are outside this measurement.

After graph capture, PyTorch counted 11.73 GiB peak allocated and 29.46 GiB reserved. The post-capture counter omits transient graph workspace held at fixed addresses. See the [pool breakdown](../split_muon/README.md#memory). Over 29 steady one-second samples, GPU busy time averaged 99.5%, memory busy time 67.9%, SM clock 2,836 MHz, power 575 W and temperature 57 °C. Memory busy time measures the fraction of time memory was active.

### Five live Nsight Systems updates

| Component | Forward ms | Backward ms | Remaining ms | Total ms | Update |
|---|---:|---:|---:|---:|---:|
| Attention, norm, projections and packing | 15.72 | 49.42 | | 65.15 | 28.75% |
| Router including balance and repair | 39.32 | 7.12 | | 46.44 | 20.49% |
| Routed experts | 13.18 | 30.97 | | 44.15 | 19.48% |
| Optimizer, clipping and updates | | | 38.47 | 38.47 | 16.98% |
| FFN norm and residuals | 6.39 | 8.75 | | 15.13 | 6.68% |
| Shared expert | 3.65 | 9.18 | | 12.84 | 5.66% |
| Device gaps | | | 3.21 | 3.21 | 1.42% |
| Embedding, head, loss and other | 0.21 | 0.41 | | 0.62 | 0.27% |
| Copies and clears | | | 0.62 | 0.62 | 0.27% |
| **Total** | **78.47** | **105.85** | **42.30** | **226.63** | **100%** |

These are mean elapsed contributions across 34,363 kernels after six warmups, from first kernel to last kernel of each update. Overlap is shared equally across active kernels and copy engines. Device gaps stay separate. This accounts for the difference between optimizer busy time and the unprofiled event span. Tracing increased the mean by 0.43%.

* **Routing** spent 22.30 ms on column quantiles, 1.22 on row quantiles, 0.85 on price arithmetic, 8.69 on quota repair and 5.61 on forward and backward Sinkhorn combined. The first update required 6–9 repair rounds per layer. Optimizer overflow repairs stayed at zero.
* **Attention** spent 3.54 ms in forward and 11.86 ms in backward MXFP8 attention kernels. Backward alone spent another 6.19 ms on inverse RoPE and QK norm, 6.07 on QKV gradient packing, 8.21 on QKV projection GEMMs and 4.77 on joining the two gradient slices. Forward concatenation cost 1.42 ms.
* **Routed experts** spent 7.52 ms on SiTU and route derivatives plus 3.18 ms on their scales and packing. The shared expert spent 9.18 ms in backward including recomputation.
* **Optimizer** spent 9.95 ms on Gram and polynomial construction, 9.77 on polynomial application, 7.07 on expert update and publication, and 5.38 on momentum.

## Same-board experiments

GPU 0 ran each schedule sequentially on the same 150 batches from the same checkpoint. Statistics use updates 11–150. Compare rows within this table. Board clocks differed from GPU 1.

| Schedule | F+B ms | Optimizer ms | Mean ms | p50 / p95 / p99 ms | k tokens/s |
|---|---:|---:|---:|---|---:|
| Original | 190.03 | 41.65 | 231.73 | 231.77 / 232.48 / 232.67 | 220.95 |
| Fused QB | 168.14 | 41.90 | 210.11 | 210.08 / 210.84 / 211.63 | 243.69 |
| Fused QB + 100 sequences per attention call | 168.34 | 41.98 | 210.37 | 210.36 / 210.93 / 211.99 | 243.38 |

The original [dispatcher](../../../rtx/routing.py) admitted fused columns for 4,096–32,768 rows and exactly 65,536. At 51,200 it used 100 blocks of 256 threads. Each lane sees 200 values, beyond the cached tile, so selection revisits strided data. Across five rounds and twelve layers this costs 60 column launches. The existing [fused implementation](../../../rtx/kernels/routing_selection.py) writes contiguous expert-major scratch during the row pass and uses a 1,024-thread byte selector. The probe only changes eligibility for this exact geometry in its own process.

The isolated pricing benchmark used four balanced ordering groups. Five replays of five rounds fell from 10.235 to 0.923 ms, **11.09×**. Prices agreed exactly across the tested inputs including ties. The full model saved **21.62 ms/update**, with exact first-step assignments and metrics. After 150 updates, validation was 0.10545 / 96.860% original and 0.10536 / 96.880% fused. These are short stability checks. A reversed-order repeat and broader tests around the dispatch boundary would strengthen the case for shipping.

### Fully batch-parallel attention

An isolated [attention probe](../../../benchmarks/probe_packed_attention_batch.py) measured 1.208× forward, 0.988× backward and 1.033× combined for one call versus two. The three synthetic checks had identical forward outputs and at most 6.05e-6 relative L2 gradient error. In the full model, switching to one call changed the first training loss from 0.0751472 to 0.0751150, accuracy from 97.351% to 97.442%, and the layer assignment digest. Two layers took one extra quota repair round each. This failed the original exact replay check. It was timed separately with its own verified signature. Validation after 150 updates was 0.10582 / 96.844%. The cause of the assignment change remains open.

**Putting every sequence in one attention call had no measurable throughput advantage.** Three additional same-board kernel profiles per schedule show why. The 1.44 ms forward concatenation disappears. The backward join still has to assemble Q, K and V into one gradient for the projection. It takes 4.93 ms compared with 4.76 ms for the split join. The inverse kernel rises from 5.78 to 6.44 ms and the attention packing kernels from 7.09 to 7.38 ms.

The [fully parallel trace](full/operations.csv) covers [33,253 launches](full/kernels.csv) in five updates, averaging 214.14 ms under tracing. Use the unprofiled table above for same-board comparisons. This trace ran on GPU 0 and the original live trace ran on GPU 1.

| Component with single attention and fused QB | Forward ms | Backward ms | Other ms | Share |
|---|---:|---:|---:|---:|
| Attention and projections | 15.17 | 52.14 | | 31.44% |
| Routed experts | 13.52 | 32.15 | | 21.32% |
| Optimizer | | | 40.77 | 19.04% |
| Router | 18.86 | 7.32 | | 12.23% |
| Norm and residual | 6.44 | 8.92 | | 7.17% |
| Shared expert | 3.75 | 9.67 | | 6.27% |
| Embedding, head and other | 0.21 | 0.37 | | 0.27% |
| Gaps, copies and clears | | | 4.85 | 2.27% |
| **Total** | **57.95** | **110.57** | **45.62** | **100%** |

With fused QB, the next useful target is the **QKV gradient path**. The inverse transform, join and gradient packing account for 6.94 + 4.94 + 6.02 = 17.90 ms per update. A first experiment could write inverse-transformed gradients directly to the projection's packed layout. The 17.90 ms includes necessary math and is an upper bound on the time at stake.

## Time to quality in the original experiments

| Tokens/expert | 96% | 97% | First 97.5% | Second consecutive ≥97.5% | Estimated training only to first 97.5% | Final loss / accuracy |
|---:|---:|---:|---:|---:|---:|---|
| 512 | 7m47s | 13m34s | 22m32s | 22m56s | 22m03s | 0.08178 / 97.646% |
| 1,024 | **6m04s** | 12m14s | 17m34s | **17m53s** | 17m04s | **0.07717** / 97.640% |
| 1,536 | 6m37s | 12m42s | 18m55s | 19m51s | 18m22s | 0.07985 / 97.555% |
| 2,048 | 6m27s | **11m50s** | **16m27s** | 19m25s | **15m58s** | 0.08145 / 97.588% |

All four runs ended at 255,897,600 tokens. The 2,048 run hit 97.513% at 216.27M tokens and dipped to 97.357% at the next check. Its final two checks were only 24 updates apart. Validation normally occurred every 3.84M tokens. These are observed crossings, with one seed and different boards across loads. The 512 and 2,048 runs used GPU 1. The middle two used GPU 0.

A trailing five-validation average gives a less volatile comparison. The first time that average reached 97.5% was **19m20s for 2,048**, 19m46s for 1,024, 19m51s for 1,536 and 24m09s for 512. The 2,048 advantage over 1,024 shrinks from 67 s to 26 s. Over the last five checks the 1,024 run averaged 97.631% and loss 0.07861, compared with 97.540% and 0.08228 at 2,048.

The dashboard sums each segment from its initial validation to its final validation. It already excludes the interruption, checkpoint tails and restart setup, including 90.05 s before the resumed validation. The first resumed update still took 6.241 s. Updates 2–51 averaged 226.00 ms versus 226.50 ms thereafter. The residual penalty is concentrated at startup. The training-only estimate sums logged steps with each segment's first update replaced by its steady median, dropping validation and capture overhead. No timing projections from the new probes enter this table.

## GPU execution and useful arithmetic

On GPU 1, the [kernel breakdown](kernels.csv) attributes 178.77 ms to RTX CuTe kernels (78.9% of the entire update), 27.15 ms to Inductor Triton, 6.12 ms to the RTX Triton pre-norm path, 6.62 ms to vendor matrix operations and 4.14 ms to other ATen CUDA kernels. Classification uses launch symbols. Copies and gaps account for the remaining 3.83 ms.

These rates count useful dense matrix products as two FLOPs per multiply-add. Each 1,024 × 1,024 product spans 51,200 rows per layer. Routed products span four times as many rows at one quarter of the hidden width. Each row below includes all twelve layers. The rates exclude packing in separate kernels and include any elementwise work fused inside the timed kernel.

| NVFP4 operation | ms | Effective TFLOP/s |
|---|---:|---:|
| QKV forward GEMM | 2.89 | 1,336 |
| QKV backward GEMMs | 8.21 | 942 |
| Output projection backward GEMMs | 2.82 | 915 |
| Routed gate/up and SiTU | 3.98 | 647 |
| Routed down | 4.03 | 320 |
| Routed gate/up input gradient | 5.88 | 438 |
| Routed hidden gradient | 2.87 | 449 |
| Routed gate/up weight gradient | 2.18 | 1,184 |
| Routed down weight gradient | 1.29 | 1,001 |

The routed down projection and gate/up input gradient each run in eight chunks per layer, with separate combine or reduction kernels. Their effective rates and the cost of materializing full-width outputs make them better profiling targets than the weight gradients. A useful comparison would change the chunking while keeping the routing, memory budget and rounding fixed.

## What limits the kernels

[Nsight Compute samples](counters.csv) cover 226 launch configurations of the original graph. Each row represents one launch in its execution context. DRAM and SM throughput use peak sustained elapsed percentages. Tensor activity is the percentage of elapsed cycles with the tensor pipe active. Occupancy measures resident warps during active cycles. Tensor activity alone cannot establish FLOP utilization.

| Sample | Kernel | DRAM | SM | Tensor active | Occupancy |
|---:|---|---:|---:|---:|---:|
| 29 | QB columns | 0.03% | 5.0% | 0% | 16.5% |
| 27 | QB rows | 5.7% | 91.7% | 0% | 89.9% |
| 7 | QKV forward | 73.1% | 76.2% | 76.2% | 19.6% |
| 11 | MXFP8 attention forward | 42.6% | 49.3% | 40.7% | 16.1% |
| 131 | MXFP8 attention backward | 48.8% | 27.5% | 27.5% | 16.8% |
| 132 | Inverse RoPE and QK norm | 80.6% | 25.1% | 0% | 95.3% |
| 137 | Join QKV gradients | 86.6% | 12.9% | 0% | 88.2% |
| 139 | QKV dual gradient preparation | 86.3% | 34.8% | 0% | 80.9% |
| 15 | FFN norm and residual | 85.0% | 3.7% | 0% | 46.6% |
| 54 | Routed gate/up and SiTU | 62.4% | 37.6% | 35.0% | 35.5% |
| 55 | Routed down | 87.0% | 21.6% | 21.6% | 17.5% |
| 99 | Routed hidden gradient | 83.2% | 22.3% | 22.3% | 19.2% |
| 100 / 101 | SiTU adjoint for dX / dW | 92.2 / 89.0% | 50.2 / 55.7% | 0% | 56.7 / 83.5% |
| 105 | Routed gate/up input gradient | 89.1% | 21.5% | 21.5% | 21.0% |
| 196 | Expert momentum | 86.1% | 2.5% | 0% | 78.8% |
| 199 | Expert Gram | 89.5% | 74.3% | 74.3% | 15.6% |
| 201 | Muon polynomial application | 59.7% | 82.0% | 82.0% | 30.4% |
| 202 | Expert update and publication | 85.5% | 28.3% | 28.3% | 32.3% |

1. **Qualify the fused selector at 51,200 × 100 first.** The original column scan exposes little parallel work. Its input fits in cache, and the sample shows almost no external traffic. The measured same-board gain is the strongest evidence.
2. **Reduce QKV gradient and expert materialization.** High DRAM throughput on the join, gradient packing, SiTU adjoint and full-width routed outputs favors eliminating intermediate reads and writes. The optimizer's momentum and publication kernels show a similar pattern.
3. **Try alternate attention backward schedules.** The sampled core uses 248 registers per thread, low occupancy and moderate DRAM traffic. Test register pressure and pipeline depth together. Low occupancy alone is inconclusive, as the Gram sample demonstrates.

Nsight Compute could not replay conditional graphs directly. The counter run expanded the observed quota loops on the first continuation batch, then verified the assignment digest and predictions against the live graph on all eight application passes. Native clocks and caches stayed enabled. Sampling a single launch per configuration can bias cache-sensitive readings. The live Nsight Systems traces supply all operation timings. Summing the sampled byte counts would omit repeated launches and misrepresent traffic per update.

## Replay

The profiling scripts target the archived experiment at revision `985843f` using the checkout at `9b2f4c4` and PyTorch 2.15.0+cu132. Reproduction requires the original work directory (common metadata, initial state and continuation tensors), first segment's 2048 directory with checkpoint, second segment's 2048 directory with plans and logs, and warm caches. The evidence bundle contains the measurements and schedules. Model weights and training data stay local.

Run from the repository root with a separate output directory per schedule. Set `NV_CACHE` (the archived nv-cache directory), `WORK`, `PREVIOUS`, `CONTINUATION` and `OUT` first. Choose one idle device. The script checks winners against the archived plans, pins the original delayed Muon schedule and fails on drift.

```bash
export CUDA_VISIBLE_DEVICES=1 RTX_ROUTING_HARD_CACHE_ENTRIES=32 OMP_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT"
cp -a "$NV_CACHE" "$OUT/nv-cache"
args=(--legacy-qb --work "$WORK" --previous "$PREVIOUS" --continuation "$CONTINUATION" --out "$OUT")
python -m benchmarks.profile_packed_batch "${args[@]}" --steps 150
nsys profile --sample=none --cpuctxsw=none --trace=cuda --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite -o "$OUT/step" \
  python -m benchmarks.profile_packed_batch "${args[@]}" --mode both --replays 5
python -m benchmarks.report_packed_profile "$OUT/step.sqlite" "$OUT/report"
```

Remove `--legacy-qb` for the fused router test. Add `--single-attention` as well for the fully parallel trace. Use `--signature` with the matching live signature to enforce assignment and output equality. Both overrides are process-local. The trace reader checks the expected kernel sequence of these graphs and depends on their concrete compiler schedules.

```bash
python -m benchmarks.probe_packed_qb "$OUT/qb.json"
python -m benchmarks.probe_packed_attention_batch "$OUT/attention.json"
metrics=$(python -c 'from benchmarks.sparse_stack_report import METRICS as m; print(",".join(m[k] for k in "read write dram sm tensor occupancy".split()))')
ncu --profile-from-start off --filter-mode per-launch-config --launch-count 1 \
  --replay-mode application --graph-profiling node --clock-control none --cache-control none \
  --metrics "$metrics" -o "$OUT/sample" python -m benchmarks.profile_packed_batch "${args[@]}" \
  --mode counter --signature "$OUT/signature.json"
ncu --import "$OUT/sample.ncu-rep" --page raw --print-units base --csv > "$OUT/sample.csv"
```
