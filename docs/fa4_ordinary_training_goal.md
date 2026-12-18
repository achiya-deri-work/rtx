# Ordinary BF16 training on the RTX 5070 Laptop

Each of the 25 ordinary BF16 workloads qualifies on the RTX 5070 Laptop through either **1.20× the faster of pinned FA4 and native Torch FA2** or **94% of dense BF16 tensor-core arithmetic capacity**. The capacity path measures RTX alone. A qualifying workload leaves the speedup tuning queue. Either path requires five wins in six blocks, with fresh confirmation of borderline passes. Each training replay computes the public forward and all three input gradients. Forward has a separate score. [Workloads](fa4_packed16_performance.md) · [Scoring and reproduction](fa4_release_scoring.md)

The implementation keeps BF16 operands, FP32 accumulation and attention state that scales linearly with sequence length.

## Current release score

The published source `a93f878cd1b0b25a` qualifies **9 of 25 full-training workloads** on the RTX 5070 Laptop with Torch 2.15.0+cu132. Four short workloads qualify by speed and five packed bidirectional workloads qualify by arithmetic capacity. Six standalone forwards qualify. The 16 open training workloads include all eight 2K packed cases, both 4K causal cases, 4K bidirectional GQA64, all four 8K causal cases, and dense causal GQA128.

| Full-training workload | Median over the faster FA2/FA4 reference or useful BF16 capacity | Blocks at threshold |
|---|---:|---:|
| Dense MHA64 | 1.349× | 6/6 |
| Packed detector MHA64 | 1.318×, then 1.331× | 5/6, then 6/6 |
| Short packed GQA128 | 1.444× | 6/6 |
| Skewed packed GQA128 | 1.262× | 6/6 |
| B16 4K bidirectional MHA128 | 94.37%, then 94.44% | 6/6 twice |
| B16 8K bidirectional MHA64 | 94.24%, then 94.40% | 6/6 twice |
| B16 8K bidirectional MHA128 | 95.01% | 6/6 |
| B16 8K bidirectional GQA64 | 94.28%, then 94.35% | 6/6 twice |
| B16 8K bidirectional GQA128 | 94.24%, then 94.28% | 6/6 twice |

On the 4K MHA128 case, a work table built from the live packed offsets orders 388 KV tiles per head by query length. Processing one head per backward launch lets adjacent heads use separate FP32 scratch. An event dependency on the main kernel two heads earlier lets the next head start before its predecessor finishes. The main kernel applies the key mask only to partial KV tiles. The FP32 comparison on the frozen case gave relative L2 errors below 0.00238 for the output and all three gradients. [Training capacity](fa4_ordinary_5070/release_pipeline_capacity.json) · [Capacity confirmation](fa4_ordinary_5070/release_pipeline_capacity_confirm.json) · [Short-case comparisons](fa4_ordinary_5070/release_pipeline_remaining.json) · [Detector confirmation](fa4_ordinary_5070/release_pipeline_remaining_confirm.json)

The two 4K bidirectional forwards reached 95.31% (MHA128) and 94.22% (GQA64). The four 8K bidirectional forwards reached 95.53%–96.51%. [Forward results](fa4_ordinary_5070/release_pipeline_forward.json) · [GQA64 confirmation](fa4_ordinary_5070/release_pipeline_forward_confirm.json)

Run `python3 benchmarks/score_fa4_release.py --candidate a93f878c --details` to reproduce the published score. Earlier whole-tree source digests include a local linear-tuner experiment. Historical evidence bundles that originally contained that file identify its omission in `PUBLICATION.txt`.

All **77 GPU attention tests passed on each of Torch 2.14.1 and 2.15.0** on the published source. The 4K regressions replay independent changes to Q and K offsets, probe empty sequences and a partial 129-key sequence, check contiguous gradients against FP32, and force the ordinary scratch allocator fallback. On the preceding development source, one memory-lifetime test observed a temporary 6 KiB increase before returning to its starting allocation. The published source passed the same assertion on both stacks. [GPU test reports, integrated patch and prototype receipts](fa4_ordinary_5070/pipeline_validation_5070.tar.gz)

The [25-workload profile](fa4_workload_profiles_5070.md) identified exposed scratch traffic in packed causal backward. A [follow-up on the RTX 5070 Laptop](fa4_midrange_training_5070.md) added three supplemental training baselines and measured lossless FP32 scratch compression at 2K and 4K. The release corpus and its seeds are unchanged.

## Preceding 8K worklist release

Source `fc5d5870f3fce346` qualifies **8/25 full-training workloads** on the RTX 5070 Laptop. All four B16 8K bidirectional combinations of MHA/GQA and head width 64/128 now qualify by dense BF16 capacity. The four short cases qualify by speed against both references. Seventeen training workloads remain open, including every causal case.

| Qualified full-training workload | Median useful BF16 capacity or speed over the faster reference | Qualifying blocks |
|---|---:|---:|
| B16 8K bidirectional MHA128 | 94.88%, then 94.97% | 6/6 twice |
| B16 8K bidirectional MHA64 | 94.13%, then 94.18% | 6/6 twice |
| B16 8K bidirectional GQA128 | 94.20%, then 94.25% | 6/6 twice |
| B16 8K bidirectional GQA64 | 94.21%, then 94.28% | 6/6 twice |
| Dense MHA64 | 1.333× | 6/6 |
| Packed detector MHA64 | 1.329× | 6/6 |
| Short packed GQA128 | 1.435× | 6/6 |
| Skewed packed GQA128 | 1.273× | 6/6 |

The MHA128 backward partitions eight heads into four pairs. Each pair has private FP32 scratch and writes into disjoint slices of the contiguous output gradients. One GPU kernel reads the live Q and K offsets and builds a table of KV tiles ordered by the number of query tiles they process. All four main backward launches reuse the table. Events let preparation and conversion overlap the adjacent group's main backward. The selector covers ordinary bidirectional B16 MHA128 with packed totals of 18,432–22,528 per side and host length bounds of 7,168–8,192 on the 36-SM SM120. The maximum relative L2 error against FP32 on the frozen workload was below 0.00239 across O, dQ, dK and dV. [Training capacity](fa4_ordinary_5070/release_worklist_capacity.json) · [Independent confirmation](fa4_ordinary_5070/release_worklist_capacity_confirm.json) · [Short-workload comparisons](fa4_ordinary_5070/release_worklist_remaining.json)

Five standalone forwards qualify. The 8K bidirectional forwards reached 96.47% for MHA128, 95.51% for MHA64, 96.00% for GQA128 and 95.57% for GQA64. The 4K bidirectional GQA64 forward reached 94.21% and 94.23%. [Forward results](fa4_ordinary_5070/release_worklist_forward.json) · [4K confirmation](fa4_ordinary_5070/release_worklist_forward_confirm.json)

All 74 attention tests passed on each of Torch 2.14.1 and 2.15.0 on the 5070. The tests checked two work tables replaying with different live offsets, padding slots left by shorter sequences, contiguous public gradients, and FP32 agreement after Q-only and independent K changes. The ordinary allocator fallback passed the same output and gradient error limits. [GPU test reports, exact release patch and prototype measurements](fa4_ordinary_5070/worklist_mha128_validation_5070.tar.gz)

### 4K bidirectional training screens

On B16 4K MHA128, the 8K two-head schedule reached **92.58%** median useful BF16 capacity. Its fifth-best block reached 92.57%, requiring 1.52% fewer whole-training cycles to qualify. A separate eight-replay Nsight trace measured a median 1.07 ms per replay with only preparation or conversion running. Reducing the dQ conversion launch to 36 CTAs lowered capacity to 92.19%.

On B16 4K GQA64, the work table and compressed scratch reached 91.37%. Splitting backward into two four-query-head passes reached **91.90%**, with a fifth-best block of 91.85%. All four candidates cleared the frozen FP32 output and gradient checks, with maximum relative L2 below 0.00240. Each recorded zero capacity wins in six blocks. Both workloads remain open for full training. [Candidate patches, six-block receipts, FP32 errors and Nsight trace](fa4_ordinary_5070/four_k_worklist_transfer_5070.tar.gz)

Running 4K MHA128 backward one head at a time reached **92.76%** median capacity. Its fifth-best block also reached 92.76%, leaving **1.32% of whole-training cycles** to recover. An eight-pass variant grouped two sequences at a time, kept all eight heads contiguous, and shared one padded FP32 accumulator across the passes. It reached **92.11%**. Both passed the frozen FP32 checks with maximum relative L2 below 0.00237 and zero capacity wins in six blocks. On this input, skipping four backward products in fully masked 16-key warps would remove 0.51% of issued training tensor arithmetic. That estimate measures arithmetic only. [Schedules, GPU receipts, tile counts and CPU coverage check](fa4_ordinary_5070/four_k_partition_width_5070.tar.gz)

The best 4K MHA128 candidate reached **93.27% median** by applying the key mask only on incomplete KV tiles within the existing backward loop. Full KV tiles accounted for 38,223 of 38,995 query-tile visits per head. The fifth-best block reached **93.10%**, leaving **0.96% of whole-training cycles** to recover. A separate loop for full tiles reached 90.92%. Its binary duplicated the MMA body and introduced 21 local-load and 18 local-store instruction sites. The single-loop binary had zero of either. Direct consumer waits on TMA transactions reached 92.40%, and masking the packed dS gradient reached 92.71%. All four variants passed the frozen FP32 checks and cleared the capacity threshold in zero of six blocks.

On two additional ragged segments with strongly negative logits, all outputs and gradients stayed finite. Relative dQ errors against independent FP64 attention were **1.36% and 1.47%** on the release, the one-head parent and both single-loop masking variants. Using the public BF16 output in the reference's softmax row correction reduced those differences to 0.59% and 0.62%. This sensitivity occurs on the release as well as the candidates. [Source patches, six-block receipts, compiled kernels and extreme-logit FP64 controls](fa4_ordinary_5070/four_k_mask_readiness_5070.tar.gz)

## Preceding two-sequence detector release

Source `7922168dc78950b8` qualifies **7/25 full-training workloads** on the RTX 5070 Laptop. Four short shapes pass by speed and three B16 8K bidirectional shapes pass by dense BF16 arithmetic capacity. The 18 open workloads include every causal training case and B16 8K bidirectional MHA128.

| Qualified full-training workload | Speed over the faster reference or useful BF16 capacity | Qualifying blocks |
|---|---:|---:|
| Dense MHA64 | 1.297× | 6/6 |
| Packed detector MHA64 | 1.297× | 6/6 |
| Short packed GQA128 | 1.447× | 6/6 |
| Skewed packed GQA128 | 1.259× | 6/6 |
| B16 8K bidirectional MHA64 | 94.13%, then 94.16% | 6/6 twice |
| B16 8K bidirectional GQA64 | 94.13%, then 94.19% | 6/6 twice |
| B16 8K bidirectional GQA128 | 94.16%, then 94.14% | 6/6 twice |

The short packed MHA64 backward now uses the middle Q and K offsets to map CTAs to heads and KV tiles for a two-sequence batch. It schedules the longer query first. The detector improved by 0.34% in median elapsed time and 0.68% in median cycles over the previous RTX schedule. It used fewer cycles in all eight blocks on both the frozen input and a sequence-order control. The 1.297× in the table is the separate whole-training comparison with forced Torch FA2 and pinned FA4. [Detector comparison](fa4_ordinary_5070/release_two_batch_detector.json) · [Other short comparisons](fa4_ordinary_5070/release_two_batch_remaining.json) · [8K capacity](fa4_ordinary_5070/release_two_batch_capacity.json) · [8K confirmation](fa4_ordinary_5070/release_two_batch_capacity_confirm.json)

Four standalone forwards qualify by capacity. B16 4K bidirectional GQA64 reached 94.22% in both runs. B16 8K bidirectional MHA64, GQA64 and GQA128 reached 95.50%, 95.59% and 96.01%, respectively. [Forward results](fa4_ordinary_5070/release_two_batch_forward.json) · [4K confirmation](fa4_ordinary_5070/release_two_batch_forward_confirm.json)

All 69 attention tests passed on each of Torch 2.14.1 and 2.15.0 on the 5070. The new CUDA graph regression changed Q and K offsets independently, compared outputs and gradients against FP32, and checked exact zero gradients for a nonempty key segment with zero queries. [GPU test reports, schedule patch and matched detector timings](fa4_ordinary_5070/two_batch_detector_validation_5070.tar.gz)

### 8K bidirectional MHA128 candidate screens

Before the shared work table, four groups of two attention heads reached **93.90% median useful BF16 capacity** on MHA128. Its fifth-best block reached **93.87%**. Closing that gap required **0.14% fewer whole-training cycles**, equivalent to **47 µs** at that block's observed clock. All six blocks fell below 94%. The graph wrote each group's gradients into disjoint slices of the public tensors and allowed its preparation and conversion to overlap adjacent groups' backward work. FP32 relative L2 errors stayed below 0.00239 across output and all three gradients, including graph replay after independently changing Q and K lengths and introducing empty segments.

Across eight traced replays, the median time with only preparation or conversion running fell from **526 µs to 352 µs**. The median overlap between a helper and a main kernel was **158 µs** in the four-group trace. The capacity runs used clock-matched hardware cycles. The traced wall times came from separate processes. Unequal head groups reached 93.78% median capacity, concurrent main backward kernels reached 93.87%, preparing all later groups early reached 93.65%, and delaying conversion until the next main was ready reached 93.57%. Lossless compression of all four BF16 results on the unpartitioned candidate reached 93.43%. The release score continues to use the seven qualified workloads above. [Exact scheduling patches, raw Nsight traces, six-block results and changing-offset numerics](fa4_ordinary_5070/d128_head_overlap_5070.tar.gz)

Transferring the compressed FP32 scratch slab and reverse dQ conversion to MHA128 reached 92.56% median full-training capacity on the 5070. Adding the 64-row forward tile reached 93.38%. Preparing all eight query heads together raised the median to **93.45%**. That candidate's fifth-best block reached **93.38%**, leaving **0.66% of whole-training cycles** to recover, or 223 µs at that block's measured clock. A separate converter that wrote packed BF16 gradients directly from registers reached 93.36%. Each candidate cleared the 94% threshold in zero of six blocks. All four passed the frozen FP32 output and gradient checks, with a largest relative L2 error below 0.00239. [Exact patches, FP32 comparisons, six-block measurements and cycle budgets](fa4_ordinary_5070/d128_compressed_training_5070.tar.gz)

## Preceding grouped GQA64 release

Source `beb901cc18359a35` qualifies **6/25 full-training workloads** on the RTX 5070 Laptop. All three 8K bidirectional cases with D64 or grouped KV heads qualify by capacity. Three short workloads qualify by speed. The packed detector, which qualified on the preceding source, missed the five-block confirmation on this source.

| Qualified full-training workload | Median useful BF16 capacity or speed over the faster reference | Qualifying blocks |
|---|---:|---:|
| B16 8K bidirectional GQA64 | 94.10%, then 94.21% | 6/6, then 5/6 |
| B16 8K bidirectional MHA64 | 94.13%, then 94.14% | 6/6 twice |
| B16 8K bidirectional GQA128 | 94.17%, then 94.14% | 6/6 twice |
| Dense MHA64 | 1.349× | 6/6 |
| Short packed GQA128 | 1.432× | 6/6 |
| Skewed packed GQA128 | 1.258× | 6/6 |

GQA64 backward now prepares row statistics and clears compressed FP32 dQ scratch in one kernel. Each block reads 16 packed query rows across all eight heads, visiting the last rows first. Its selector uses the same device and packed-length bounds as compressed MHA64 with two KV heads. On the frozen workload the largest relative L2 error against FP32 across output and all three gradients was 0.00241. [GQA64 initial](fa4_ordinary_5070/release_grouped_gqa64.json) · [GQA64 confirmation](fa4_ordinary_5070/release_grouped_gqa64_confirm.json) · [MHA64 confirmation](fa4_ordinary_5070/release_grouped_mha64_confirm.json) · [GQA128 confirmation](fa4_ordinary_5070/release_grouped_gqa128_confirm.json)

Packed detector MHA64 reached 1.310× in its first run with five qualifying blocks. Its confirmation reached 1.239× with four qualifying blocks. The captured RTX kernel names match the preceding source. Both misses in confirmation were against pinned FA4. The detector remains open under the sustained rule. [Short-workload comparisons](fa4_ordinary_5070/release_grouped_short.json) · [Detector confirmation](fa4_ordinary_5070/release_grouped_short_confirm.json)

Four standalone forwards qualify by capacity. The 4K bidirectional GQA64 case reached 94.21% and 94.23%. The 8K bidirectional MHA64, GQA64 and GQA128 cases reached 95.50%, 95.57% and 95.96%, respectively. [Forward results](fa4_ordinary_5070/release_grouped_forward.json) · [4K confirmation](fa4_ordinary_5070/release_grouped_forward_confirm.json)

All 68 attention tests passed on each of Torch 2.14.1 and 2.15.0 on the 5070. GQA64 graph replay changed query and key offsets independently, exercised empty and ragged sequences, and compared the output and all three gradients against an independent FP32 reference. Among the remaining large workloads, historical hardware-cycle measurements put 8K bidirectional MHA128 closest to the capacity threshold. Its fifth-best block reached 92.08%, which requires a 2.05% reduction in whole-training cycles to reach 94%. [Test reports, release patch, candidate screens and historical ranking](fa4_ordinary_5070/grouped_scratch_validation_5070.tar.gz)

## Preceding compressed MHA64 release

Source `1c8c2f2411e0c365` qualifies **6/25 full-training workloads** on the RTX 5070 Laptop. B16 8K bidirectional MHA64 now qualifies through arithmetic capacity. Its median was **94.12%** initially and **94.13%** in an independent confirmation. Five of six blocks cleared 94% in each run. B16 8K bidirectional GQA128 remained above threshold in all twelve blocks. These two workloads have left the full-training comparison queue. [MHA64 initial](fa4_ordinary_5070/release_reverse_mha64.json) · [MHA64 confirmation](fa4_ordinary_5070/release_reverse_mha64_confirm.json) · [GQA128 initial](fa4_ordinary_5070/release_reverse_gqa128.json) · [GQA128 confirmation](fa4_ordinary_5070/release_reverse_gqa128_confirm.json)

| Qualified full-training workload | Median useful capacity or speedup over the faster reference | Qualifying blocks |
|---|---:|---:|
| B16 8K bidirectional MHA64 | 94.12%, then 94.13% | 5/6 twice |
| B16 8K bidirectional GQA128 | 94.17%, then 94.14% | 6/6 twice |
| Dense MHA64 | 1.351× | 6/6 |
| Packed detector MHA64 | 1.326× | 6/6 |
| Short packed GQA128 | 1.433× | 6/6 |
| Skewed packed GQA128 | 1.260× | 6/6 |

All four short workloads cleared the speed gate against forced Torch FA2 and pinned FA4. Four standalone forwards qualify by capacity. B16 4K bidirectional GQA64 reached 94.22% twice. B16 8K bidirectional MHA64, GQA64 and GQA128 reached 95.51%, 95.57% and 95.92%, respectively. [Short workloads](fa4_ordinary_5070/release_reverse_short.json) · [Forward results](fa4_ordinary_5070/release_reverse_forward.json) · [4K confirmation](fa4_ordinary_5070/release_reverse_forward_confirm.json)

The new MHA64 backward places its FP32 accumulator and row statistics in a driver-verified, losslessly compressed allocation. The final conversion visits packed tiles in reverse order. Each CTA discards its scratch cache lines after its threads have finished reading them. The selector covers ordinary bidirectional BF16 MHA with eight heads, width 64, batch 16, host bounds 6,144–8,192 and packed totals 16,384–24,576 on the 36-SM SM120. CUDA graphs retain private allocations across replays. The experimental GQA64 neighbor reached **94.03%** median, with **4/6** blocks over threshold, so its training qualification remains open. [Candidate screens and allocator lifetime evidence](fa4_ordinary_5070/d64_compressed_reverse_5070.tar.gz)

All **66 attention tests passed on each of Torch 2.14.1 and 2.15.0** on the 5070. Tests verified separate compressed mappings for two simultaneously live graphs, release of each mapping when its graph retired, and FP32 agreement after independently changing Q/K offsets and poisoning the outputs. A separate test used 18,418 queries, 21,779 keys, maximum query and key lengths of 7,169 and 7,489, and a softmax scale of 0.1875. Maximum relative L2 error across O/dQ/dK/dV was below 0.00248 with both the compressed allocator and the ordinary fallback. The package wheel and source distribution both include the native allocator source. [Exact release patch, test reports and asymmetric-input checks](fa4_ordinary_5070/reverse_release_validation_5070.tar.gz)

## Preceding streamed GQA128 release

Source `d3874b694dc124d0` qualifies **5/25 full-training workloads** on the RTX 5070 Laptop. Four short workloads qualify by speed. Packed B16 8K bidirectional GQA128 qualifies by useful BF16 arithmetic capacity. The scorer leaves 20 workloads open on this source. [Scoring and reproduction](fa4_release_scoring.md)

| Full forward and backward | Useful capacity or speedup over faster reference | Blocks at or above threshold |
|---|---:|---:|
| B16 8K bidirectional GQA128 | 94.14% capacity, then 94.18% | 6/6 twice |
| Dense MHA64 | 1.339× | 6/6 |
| Packed detector MHA64 | 1.326×, then 1.326× | 5/6, then 6/6 |
| Short packed GQA128 | 1.434× | 6/6 |
| Skewed packed GQA128 | 1.257× | 6/6 |

The 8K backward uses three spare producer warps to prepare row statistics and FP32 dQ scratch. The final contributor to each 512-row stripe writes its BF16 gradient. The captured training graph contains forward, stripe initialization and backward. The largest FP32-relative L2 error across O, dQ, dK and dV was below 0.00239 on the frozen case. Reaching the capacity threshold retired this workload from comparator timing. [Initial capacity](fa4_ordinary_5070/release_streamed_captrain.json) · [Independent confirmation](fa4_ordinary_5070/release_streamed_captrain_confirm.json) · [Four short comparisons](fa4_ordinary_5070/release_streamed_short.json) · [Detector confirmation](fa4_ordinary_5070/release_streamed_short_confirm.json)

Four standalone forwards also qualify by capacity. B16 4K bidirectional GQA64 reached 94.22% in both runs. The 8K bidirectional forwards reached 95.52% for MHA64, 95.58% for GQA64 and 96.00% for GQA128. [Forward measurements](fa4_ordinary_5070/release_streamed_forward.json) · [4K confirmation](fa4_ordinary_5070/release_streamed_forward_confirm.json)

All **62 attention tests passed on each of Torch 2.14.1 and 2.15.0** on the 5070. The new public training replay test overwrites O and all three gradients with NaNs before each replay, changes Q and K offsets independently, and checks against FP32 through empty segments and ragged tails. [Test reports and exact kernel change](fa4_ordinary_5070/streamed_stripe_validation_5070.tar.gz)

### Open 8K bidirectional workloads

On MHA64 and GQA64, the 5070 driver granted hardware compression for the FP32 dQ scratch. With the same virtual allocation method, uncompressed scratch reached 93.26% and 93.04% median useful training capacity. Compressed scratch reached 93.91% and 93.70%. Fitting the two FP32 row-statistics arrays in the same allocation and discarding dQ scratch lines after their final read brought the medians to **93.97% and 93.80%**. The fifth-best blocks were **93.953% and 93.677%**, respectively. At the same clocks those blocks need another **0.050% and 0.344% reduction in full-training cycles** to qualify. A 20 MiB persisting L2 window reduced capacity on both workloads. These private allocations were held for each captured benchmark graph. [Sources, allocation checks, FP32 errors and per-block cycles](fa4_ordinary_5070/long_bidi_scratch_screens_5070.tar.gz)

On MHA128, combining a 64-row forward tile with the streamed backward that helped GQA128 reached **91.81%**. Moving conversion after the head's query loop yielded **91.80%**. Both passed the FP32 checks and cleared 94% in zero of six blocks. Retaining ordinary preprocessing and moving only dQ conversion into backward on the D64 workloads reached 92.23% for MHA64 and 92.15% for GQA64. The shipping dispatch retains the previously qualified kernels. [Candidate measurements](fa4_ordinary_5070/long_bidi_scratch_screens_5070.tar.gz)

## Preceding 8K causal register-policy release

Source `128541dd37c3ceb1` qualifies **4/25 whole-training workloads**. All four short workloads passed the speed gate. B16 8K causal MHA64 reached **1.027×** the faster reference (0/6 qualifying blocks). Twenty workloads have no training comparison on this exact source. [Paired training measurements](fa4_ordinary_5070/release_eight_causal_training.json)

An experimental source now qualifies the **whole B16 8K bidirectional GQA128 training graph** through the arithmetic gate. Its three producer warps prepare row statistics and dQ scratch during backward, and the last contributing CTA converts each completed dQ stripe to BF16. Source `e2a2f4c1a7405d82` achieved **94.19%** median useful capacity initially and **94.16%** on independent confirmation, clearing 94% in all twelve blocks. The worst relative L2 error across O/dQ/dK/dV was below 0.00239. To reproduce this source, apply the archived streaming patch to its included base and set `DEMAND = True` in `rtx/_fa4/sm120/bwd_runtime.py` before launching the public benchmark. This result belongs to the prototype. The four current-source training passes above are scored separately. [Qualification](fa4_ordinary_5070/capacity_experimental_gqa128_stream94.json) · [Fresh confirmation](fa4_ordinary_5070/capacity_experimental_gqa128_stream94_confirm.json) · [Source, algorithm and changing-offset checks](fa4_ordinary_5070/demand_stripe_prep_5070.tar.gz)

Four public forwards qualify under the **94%** arithmetic gate. The newly qualifying B16 4K bidirectional GQA64 forward measured **94.24%** initially and **94.22%** in a fresh confirmation, with all six blocks above 94% in each run. Fresh confirmation medians for the three 8K bidirectional forwards were 95.52% for MHA64, 95.58% for GQA64 and 95.96% for GQA128. [4K initial measurement](fa4_ordinary_5070/release_util94_forward.json) · [4K confirmation](fa4_ordinary_5070/release_util94_forward_confirm.json) · [8K initial measurements](fa4_ordinary_5070/release_eight_causal_forward.json) · [8K confirmation](fa4_ordinary_5070/release_eight_causal_forward_confirm.json)

All four 8K bidirectional **main backward kernels** now qualify. For the two D128 releases, the 5070 measured GQA128 at **94.85% and 94.86%** and MHA128 at **94.29% and 94.32%** across two independent processes each. All 12 launches per workload passed. Each launch computed 955.174 billion useful BF16 operations. The kernel-level denominator uses summed cycles across 36 SMs and a measured 508.03 dense BF16 FLOPs per SM cycle. In the earlier GQA128 exploratory screen, giving dQ reductions high or low L2 retention priority yielded 94.68% and 94.70% respectively. The release uses the original cache policy. The two previously exempt D64 binaries matched the loaded kernels in their hardware captures. Whole-training qualification continues to include preprocessing and gradient conversion. [D128 profiler reports, FP32 checks and cache-policy comparisons](fa4_ordinary_5070/util94_d128_backward_5070.tar.gz) · [D64 counters](fa4_ordinary_5070/bidi_8k_d64_bwd_confirmation.tar.gz) · [60 passing tests on each supported Torch stack and D64 binary verification](fa4_ordinary_5070/eight_causal_validation_5070.tar.gz)

On B16 8K causal MHA64 the 36-SM backward now uses the fixed register allocation that previously helped the 4K causal workload. The frozen workload improved **1.0171× in elapsed training throughput and 1.0249× by cycles** over source `a85a4d5a`. The asymmetric neighbor (7,169 maximum query length and 7,489 maximum key length, with empty segments) improved **1.0207× and 1.0247×**, respectively. Both metrics improved in all twelve paired blocks. On the frozen case, dividing useful work by the preceding same-device calibration gives 85.55% of capacity for the parent and 87.68% for the candidate. Both implementations passed the FP32 checks for O/dQ/dK/dV as the captured offsets changed. [GPU timings, dispatch checks, exact selector and captured replay](fa4_ordinary_5070/eight_causal_static_5070.tar.gz)

A separate experiment carried the dense 16×64 backward tile to packed 2K causal GQA128. It used two smaller blocks per SM by resource limits and kept one KV owner per head group. The frozen output and gradients passed the FP32 checks, but full training took longer in all four blocks. Median throughput was **0.9443× elapsed and 0.9565× by cycles** relative to the 32×128 packed kernel, which also converts dQ by stripe. Packed GQA128 keeps its previous dispatch. [Kernel change, selected configurations, timing and FP32 receipts](fa4_ordinary_5070/packed_compact_gqa128_5070.tar.gz)

A fixed register budget also changed the compiled inner loop of four other open workloads. For 8K causal GQA64 it added eight local loads and one local store. For 8K causal MHA128 and GQA128 it introduced 50/45 and 47/36 local load/store instructions, respectively. At 4K bidirectional GQA64 it introduced three local loads. The 4K causal MHA64 positive control instead reduced the inner loop by twelve instructions and one local load. These are compiler results; the four additional cases did not enter the GPU timing queue. [Machine code, compiler inputs and positive control](fa4_ordinary_5070/static_register_long_offline.tar.xz)

On 4K bidirectional GQA64, a 64×96 pipelined forward cut the number of online-softmax panel transitions per query row by 32.9% but shared each KV panel across half as many query rows as the 128×64 release tile. It reached 91.74% median useful forward capacity against 94.19% for the release. Median forward and whole-training elapsed ratios were 0.9396× and 0.9757×. Both arms passed the FP32 O/dQ/dK/dV checks. [Exact forward change, compiled resources and paired GPU samples](fa4_ordinary_5070/four_k_gqa64_panel_5070.tar.gz)

Keeping the release's 128×64 tile on 4K bidirectional GQA64 isolates the cost of overlapping the next QK product with the current softmax and PV. For the same concrete packed layout, offline SM120 compilation increased registers per thread from 218 to 255 and stack size from 0 to 360 bytes. The candidate binary contains 119 local-load and 11 local-store instruction sites; the release binary contains zero of each. These static counts do not measure traffic per replay. The register pressure argues against spending a target timing run on this schedule. [Both cubins, candidate patch and offline compiler driver](fa4_ordinary_5070/four_k_gqa64_same_tile_offline.tar.gz)

The comparisons and break-even studies below used the former 95% gate. Their recorded measurements are unchanged. The current score above uses 94%.

## Preceding compact dense release

Source `a85a4d5a1001e857` qualifies **4/25 full-training workloads**. Dense MHA64 (1.320×), detector MHA64 (1.313×), short packed GQA128 (1.445×), and skewed short packed GQA128 (1.262×) passed all six blocks. The four changed paths below each passed zero of six against the 1.20× criterion. Seventeen other training workloads have no comparison on this exact source. [Public training blocks, kernel identities and numerical checks](fa4_ordinary_5070/release_compact_training.json)

| Changed workload | Median speedup over the faster of FA2 and FA4 |
|---|---:|
| Dense causal GQA128, 1,536 square | 0.999× |
| B16 2K bidirectional MHA64 | 0.998× |
| B16 2K bidirectional GQA64 | 1.021× |
| B16 4K causal MHA64 | 0.986× |

Three B16 8K bidirectional forwards qualified at **95.53%** of calibrated dense BF16 capacity for MHA64, **95.54%** for GQA64 and **95.96%** for GQA128 (fresh confirmation medians). All three cleared 95% in 6/6 initial blocks and 6/6 fresh blocks. These forwards leave the comparator queue. The current MHA64 and GQA64 main backward binaries are byte-identical to the binaries captured in the original two hardware runs per workload. Both kernels passed all 12 launches, with minimum useful capacity of 95.52% and 95.11% respectively. Those two main kernels also leave the tuning queue. The public training graphs include the remaining gradient helpers. [Initial RTX-only samples](fa4_ordinary_5070/release_compact_forward.json) · [Fresh RTX-only confirmation](fa4_ordinary_5070/release_compact_forward_confirm.json) · [Main backward counters](fa4_ordinary_5070/bidi_8k_d64_bwd_confirmation.tar.gz) · [Verified cubins, launch geometry and independent verification script](fa4_ordinary_5070/bidi_d64_main_binary_equivalence.tar.gz)

Two experimental Q64 forward kernels also earned capacity exemptions on B16 bidirectional MHA128. They reached 95.31% at 4K in two independent runs and 96.48% at 8K in six blocks. Both source-specific experiments are closed for forward speed tuning. The release uses Q128 on those two workloads based on the observed elapsed training times. [4K forward experiment](fa4_ordinary_5070/long4k_mha128_forward_5070.tar.gz) · [8K forward experiment](fa4_ordinary_5070/long_mha128_forward_5070.tar.gz)

The exact combined source passed **all 60 attention and dispatch tests on both Torch 2.14.1+cu132 and Torch 2.15.0+cu132**. The suite includes the compact dense causal gradients in both rectangular orientations and the packed backward tests with changing offsets. [Exact combined patch, command and per-stack test reports](fa4_ordinary_5070/compact_training_validation_5070.tar.gz)

The 36-SM SM120 backward kernel now skips four unused tensor products when a warp owns no live keys in a 2K bidirectional D64 batch. For the frozen MHA64 and GQA64 batches this improved median whole-training throughput by **1.0051×** and **1.0243×**, respectively, over source `8033ca69`. The target counter on GQA64 fell from 156.66 to 152.91 billion issued BF16 operations. The D64 experiment used source `cdfcd0d312dd67f9`.

| B16 2K bidirectional, D64 | MHA elapsed speedup | GQA elapsed speedup |
|---|---:|---:|
| Frozen workload | 1.0051× (5/6) | 1.0243× (6/6) |
| Unequal Q/K lengths with empty segments | 1.0051× (3/4) | 0.9982× (2/4) |
| Lengths straddling a key-panel boundary | 1.0090× (3/4) | 1.0196× (4/4) |

Each cell shows parent time divided by candidate time, with elapsed-time wins in parentheses. The candidate used fewer cycles in all 28 blocks. The changing-offset capture checked O, dQ, dK and dV against FP32 after independent empty query and key segments, aligned panels and restoration. [Code change, per-block timings, counter reports and numerical checks](fa4_ordinary_5070/medium_bidi_d64_warp_loops_5070.tar.gz)

For B16 4K causal MHA64, the backward kernel keeps its 64×128 tile and uses a fixed register allocation across the producer and consumer warps. The previous kernel redistributed registers when each warp began. On the 5070, fixed allocation improved full-training elapsed throughput by **1.0143×** on the frozen workload and **1.0208×** and **1.0072×** on two rectangular distributions. It reduced cycles in all 14 blocks (median speedups 1.0247×, 1.0243× and 1.0251×). The additional causal warp guard increased cycles in every block against fixed allocation alone. Changing-offset replay passed for all three variants, including empty query and key segments. [GPU samples, FP32 checks, compiled instructions and exact changes](fa4_ordinary_5070/long_causal_static_5070.tar.gz)

Dense causal GQA128 now uses four consumer warps plus a TMA producer group for near-square lengths of 1,409–1,600, with at most 64 tokens of Q/K difference, on the qualified device. Its 16×64 backward tile fits two blocks per SM by compiled resource limits. Compared with the previous 32×128 tile, training gained **1.0232×** elapsed on 1,536 square, **1.0475×** on 1,473 queries and 1,457 keys, and **1.0217×** on 1,569 queries and 1,599 keys. All 18 blocks improved in both elapsed time and cycles. The cycle gains were 0.55%, 3.04% and 1.05%. The first square timing attempt failed a clock-agreement check during warm-up; both arms used 40 replays per interval in the full three-shape retry. [Exact selector, compiled kernel, raw counters, elapsed times and FP32 errors](fa4_ordinary_5070/dense_compact_tma_5070.tar.gz)

## Preceding D128 loop release

Source `8033ca69e6bef67a` qualifies **4/25 whole-training workloads**. Dense MHA64 (1.343×), packed detector MHA64 (1.318×), short packed GQA128 (1.449×) and skewed packed GQA128 (1.264×) each passed all six paired blocks. The changed 2K bidirectional MHA128 and GQA128 workloads reached **1.012× and 1.035×** the faster reference respectively, with zero of six blocks at 1.20×. The other nineteen workloads have no whole-training receipt on this digest. [Three-backend times, forced-kernel symbols and FP32 checks](fa4_ordinary_5070/release_bidi_loops_training.json)

Three 8K bidirectional forwards also qualify under the arithmetic exception. The final source passed all six blocks in each of two RTX-only runs for **MHA64 (95.52%)**, **GQA64 (95.56%)** and **GQA128 (95.94%)**, using the fresh confirmation medians. Their end-to-end training workloads still require a qualifying backward path. [Initial capacity run](fa4_ordinary_5070/release_bidi_loops_forward.json) · [Independent confirmation](fa4_ordinary_5070/release_bidi_loops_forward_confirm.json)

On the packed B16 2K bidirectional D128 workloads, a warp that owns no live keys now branches around the four unused matrix products for its entire query loop. It still publishes zero dS values for its key rows, computes both dQ feature chunks and participates in the same barriers. In the compiled kernel the inactive loop has 32 HMMA instructions per query tile and the active loop has 160. The 5070 hardware count on GQA128 fell from **311.51 billion to 304.13 billion issued BF16 operations**, exactly the 2.37% predicted by the ragged geometry.

| Workload on the 5070 | Training elapsed speedup over the predicated kernel | Training speedup by cycles | Elapsed wins |
|---|---:|---:|---:|
| 2K bidirectional MHA128 | 1.0165× | 1.0221× | 6/6 |
| 2K bidirectional GQA128 | 1.0152× | 1.0214× | 6/6 |
| Unequal Q/K lengths and empty segments, MHA128 | 1.0198× | 1.0188× | 4/4 |
| Unequal Q/K lengths and empty segments, GQA128 | 1.0048× | 0.9991× | 4/4 |
| Alternating 1,279/1,281 keys, MHA128 | 1.0198× | 1.0262× | 4/4 |
| Alternating 1,279/1,281 keys, GQA128 | 1.0148× | 1.0205× | 4/4 |

The final release passed all **54 GPU attention tests on Torch 2.14.1+cu132 and all 54 on Torch 2.15.0+cu132**, including changed offsets and empty segments. [Per-stack test reports and verification command](fa4_ordinary_5070/bidi_loops_validation_5070.tar.gz)

Both kernel variants passed captured replay with changing offsets. The GQA-only candidate and the combined MHA/GQA candidate produced identical GQA machine code. [Paired timing blocks, counter receipt, changing-offset checks and compiled kernels](fa4_ordinary_5070/medium_bidi_warp_loops_5070.tar.gz)

The same loop split was also evaluated on causal D128, where each warp can start contributing partway through the query sweep. For MHA128 both versions already issued 156.98 billion BF16 operations. The candidate increased local-memory load traffic from 56.6 MB to 376.7 MB and store traffic from 56.6 MB to 390.3 MB. It lost all six training elapsed-time blocks, with a median ratio of 0.990×. For GQA128 the candidate reduced issued work from 161.02 billion to 156.98 billion operations, but gained only 0.13% in median training cycles and 0.44% in median elapsed time, winning four of six on each measure. Both passed changed-offset causal replay. The release retains the preceding causal implementation. [Candidate, paired training timings and Nsight Compute captures](fa4_ordinary_5070/medium_causal_warp_loops_5070.tar.gz)

## Preceding bidirectional predicated kernel

Source `83167ca68d027cc6` extends the packed B16 bidirectional D128 backward on the 36-SM RTX 5070 Laptop. If all 16 keys assigned to a warp fall past the live sequence end, the warp predicates off the arithmetic for four matrix products. It still contributes to dQ and participates in synchronization. The host selects the original kernel when the total key count and maximum length guarantee that every sequence fills its final 128-key panel.

| B16 2K bidirectional | Training elapsed speedup over preceding RTX | Training cycle speedup | Elapsed wins | Cycle wins |
|---|---:|---:|---:|---:|
| MHA128 | 1.0044× | 1.0028× | 5/6 | 6/6 |
| GQA128 | 1.0059× | 1.0032× | 5/6 | 6/6 |

The release qualifies **4/25 full-training workloads**. Dense MHA64 (1.326×), packed detector MHA64 (1.322×), short packed GQA128 (1.444×) and skewed packed GQA128 (1.281×) each passed all six blocks against the faster of pinned FA4 and forced Torch FA2. The two changed 2K bidirectional cases measured 0.992× for MHA128 and 0.970× for GQA128, with zero of six blocks at 1.20× in either case. Nineteen workloads have no full-training receipt on this digest. [Paired external benchmarks and FP32 checks](fa4_ordinary_5070/release_bidi_tail_training.json)

The candidate and preceding release also ran on aligned and unequal-length neighbors. Across those controls and the two frozen workloads it used fewer cycles in 27 of 28 paired blocks. On the fully aligned GQA control it took 0.27% longer in median elapsed time. The release selector bypasses the optimization when the host can establish that alignment. Changed-offset graph replay checked different empty Q and K segments, fully aligned panels and restoration of the original inputs. Relative L2 error stayed below 0.00239 on every checked nonempty segment for O/dQ/dK/dV. [Matched training, numerical checks, implementation and selector change](fa4_ordinary_5070/medium_bidi_tail_control_5070.tar.gz)

On the frozen 2K bidirectional GQA128 input, source-level instrumentation counted **2,433,679,360 → 2,376,007,680 predicate-enabled HMMA thread instructions**, a 2.37% reduction. Both versions still issued **76,052,480 HMMA warp instructions** and the tensor-path counter reported **311,510,958,080 BF16 operations** in each. The 5070 compiler predicated the instructions in place. The elapsed speedups above are measured independently. All **54 GPU attention tests passed on each of Torch 2.14.1 and 2.15.0**, including both head layouts under captured backward replay with changing offsets. [Target machine code, predicate counters, dispatch checks and GPU test reports](fa4_ordinary_5070/bidi_tail_hardware_and_tests.tar.gz)

Three release forwards qualify through arithmetic capacity. On the 8K bidirectional workload, fresh confirmation medians were **95.53% for MHA64**, **95.57% for GQA64** and **95.96% for GQA128**. Each passed six of six blocks in both RTX-only runs. These forward phases leave the comparison queue. Their public training graphs still include the gradients and helper kernels. [RTX-only capacity samples](fa4_ordinary_5070/release_bidi_tail_forward.json) · [Fresh confirmation](fa4_ordinary_5070/release_bidi_tail_forward_confirm.json)

## Preceding per-head causal GQA128 release

Source `2b0c9d0869578056` qualifies **4/25 whole-training workloads**. On the 36-SM RTX 5070 Laptop the medium packed causal GQA128 backward now converts FP32 dQ to BF16 as each query head finishes. Each KV panel signals completion for the query stripes it covers. The final contributor to each stripe writes the public dQ, removing a separate conversion kernel. Each replay uses the live query and key offsets. A separate initialization handles stripes with no visible keys.

On the frozen B16 2K causal GQA128 workload the exact public change improved full-training throughput over the preceding release by **1.0131× in elapsed time and 1.0147× by cycles**, winning all six blocks on both measures. In the three-backend comparison it reached **1.056×** the faster reference, with zero of six blocks at 1.20×. The four short training workloads passed all six blocks each, at **1.338×** for dense MHA64, **1.327×** for packed detector MHA64, **1.445×** for short packed GQA128 and **1.274×** for skewed packed GQA128. Twenty workloads have no whole-training receipt on this digest. [Three-backend training times and FP32 comparisons](fa4_ordinary_5070/release_per_head_training.json)

In the paired RTX-only run, median useful whole-training capacity rose from **73.88% to 75.02%**. The development variant also won all six cycle blocks on a second square length distribution and on a rectangular neighbor with empty segments. Converting after all four query heads together had lost all three initial cycle blocks. [Controlled screens, public timing and exact patch](fa4_ordinary_5070/medium_causal_per_head_5070.tar.gz)

The three 8K bidirectional forwards again qualify through the **95% arithmetic exception**. Fresh RTX-only confirmation medians were **95.52% MHA64**, **95.56% GQA64** and **95.91% GQA128**. Each passed all six blocks in both runs. [Initial capacity measurement](fa4_ordinary_5070/release_per_head_forward.json) · [Independent confirmation](fa4_ordinary_5070/release_per_head_forward_confirm.json)

An isolated forward selector for B16 all-long 4K bidirectional MHA128 also cleared the capacity gate. With 64 query rows per tile, candidate `dd43bd206502c75c` reached **95.310% and 95.313%** in two independent RTX-only runs, each passing six of six blocks. Against the release's 128-row tile it used 4.06% fewer forward cycles, but whole-training elapsed speed was 1.0016× on the frozen workload (three of six faster) and 0.9957× on an asymmetric neighbor (zero of four faster). FP32 relative L2 error stayed below 0.00238 for O/dQ/dK/dV on both shapes. The shipping default remains 128 rows. The forward exemption is specific to the experimental selector. [Exact selector, calibrated qualification and end-to-end timings](fa4_ordinary_5070/long4k_mha128_forward_5070.tar.gz)

All **52 GPU attention tests passed on each of Torch 2.14.1 and 2.15.0**. A separate CPU enumeration of all 4,198,401 Q/K length pairs from 0 through 2,048 checked the expected number of contributing panels and the zero-writer case for every live stripe. In a six-replay Systems trace the median kernel times were 1.416 ms forward, 3.816 ms backward including dQ conversion, 0.612 ms preprocessing, 1.59 µs initializing stripe counters and 1.04 µs sorting the batch. The three helpers together consumed 10.51% of the summed median times. The combined backward kernel achieved 79.72% useful BF16 capacity in a separate Compute capture. [Test reports, election check, traces and counter calculation](fa4_ordinary_5070/per_head_qualification_and_profile.tar.gz)

## Preceding medium causal GQA128 warp-guard release

Source `801f0a79ca2771f9` qualifies **4/25 training workloads**. The 36-SM RTX 5070 now skips four of the five backward matrix products for a warp when all sixteen keys that it owns are masked on medium packed causal GQA128. The warp still participates in synchronization and the dQ calculation. This uses the same kernel as causal MHA128, with the existing GQA batch ordering and gradient conversion.

| Packed causal GQA128 | Training speedup over preceding RTX | Integrated-cycle speedup | Blocks faster in both metrics |
|---|---:|---:|---:|
| Frozen B16 2K workload | 1.0248× | 1.0252× | 6/6 |
| Square neighbor with a different length distribution | 1.0294× | 1.0251× | 6/6 |
| Unequal Q/K lengths and empty segments | 1.0242× | 1.0243× | 6/6 |

The canonical workload improved from 72.38% to 74.18% useful whole-training capacity in the paired RTX comparison. It scored **0.989×** the faster of forced FA2 and pinned FA4 (zero of six at 1.20×). The speed criterion uses the faster reference within each paired block. Four short cases passed six of six training blocks each, at 1.312× dense MHA64, 1.322× packed detector MHA64, 1.442× short packed GQA128 and 1.270× skewed packed GQA128. The remaining twenty workloads have no full-training receipt on this digest. [Controlled improvement, neighboring shapes and live-offset checks](fa4_ordinary_5070/medium_gqa128_warp_guard_5070.tar.gz) · [Target and short-case three-backend receipts](fa4_ordinary_5070/release_gqa_guard_training.json)

Three 8K bidirectional forwards passed the capacity gate in all six blocks of two independent RTX-only runs. Fresh confirmation medians were **95.53% MHA64**, **95.57% GQA64** and **95.95% GQA128**. Each Torch stack (2.14.1 and 2.15.0) passed all 52 attention tests, including captured MHA and GQA backward replay with changed offsets, separate empty segments and fully masked query prefixes. [First capacity run](fa4_ordinary_5070/release_gqa_guard_forward.json) · [Confirmation](fa4_ordinary_5070/release_gqa_guard_forward_confirm.json) · [Supported-stack reports](fa4_ordinary_5070/gqa_guard_validation_5070.tar.gz)

On the integrated 2K GQA128 graph, the forward and main backward kernels reached **85.82% and 84.31%** of calibrated useful tensor capacity. Their issued BF16 tensor arithmetic exceeded useful work by 4.98% and 7.34%. A separate six-replay trace measured medians of 1.397 ms forward, 3.416 ms main backward, 0.515 ms preparing row statistics and scratch, 0.344 ms converting dQ, and 0.00082 ms ordering the batch. Preparation and conversion accounted for 15.15% of the summed kernel medians. The three-backend timing blocks would require an 18.59% uniform cut in RTX elapsed time to put their fifth-best block at 1.20×, with reference times held fixed. These two percentages come from separate captures under changing clocks. [Profiling inputs, raw counter exports, trace and calculation](fa4_ordinary_5070/medium_gqa128_guard_profile.tar.gz)

A candidate that also shortened dQ's key-reduction range on diagonal tiles and bypassed per-element masking on interior tiles improved training by 1.0205× over the preceding RTX implementation. In a direct comparison those additions cost about 0.8% in cycles relative to using the warp guard alone. A separate dense 1,536-row GQA128 experiment with the guard alone won two of three blocks. The release change applies to packed workloads. [Diagonal candidate, source and attribution](fa4_ordinary_5070/medium_gqa128_diagonal_prefix_5070.tar.gz)

For 8K causal GQA64 forward, doubling the KV tile from 64 to 128 while keeping 128 query rows dropped median useful BF16 capacity from 93.57% to 75.85%. The wider tile ran at 0.805× the ordinary tile's elapsed throughput and lost all four paired blocks. A second screen paired 64 query rows with 128 keys. Its median capacity was 75.74% and it also lost all four elapsed-time blocks. All three tiles agreed with the independent FP32 reference within 0.0020 relative L2. The ordinary release keeps 64 keys per tile. [Forward graphs, calibration and raw samples](fa4_ordinary_5070/causal_forward_width_5070.tar.gz)

On this same 8K causal forward the 128-row tile packs four query heads together, covering 32 physical query positions. Every consumer warp owns a visible score in every KV panel it visits. Counting individual matrix instructions, 1.134% of the issued QK and PV instructions operate entirely on masked fragments. Omitting all of them at equal cost per instruction would raise 93.57% to 94.64%. [Exact fragment counts and mapping](fa4_ordinary_5070/causal_forward_gqa64_mask_counts.tar.gz)

For 2K causal GQA128, a CPU model used the measured kernel times and the order in which the 36 SMs receive tiles. Its best two-group schedule runs sequences 14–15 first, then 0–13. It projects 494 µs of overlap between helper and math kernels, with 277 µs lost while the smaller math grids finish. The remaining 217 µs, or 3.83% of the measured training time, is the budget for contention and additional launches. In a separate calculation, retaining the same preparation reads and writes and reaching the board's peak bandwidth would save 72 µs, or 1.26% of training. These are projections. [Partition model, source measurements and assumptions](fa4_ordinary_5070/medium_causal_sequence_budget.tar.gz)

A two-dimensional backward partition with 64 query rows per CTA and two KV ranges on this 2K causal workload would write 83.89 MB of dQ partial sums and 498.07 MB of dK/dV partial sums. Even allowing the final reduction exclusive use of the entire L2 cache, reading the remaining partials at peak bandwidth would take 1.43 ms. The observed preparation and conversion kernels together took 0.86 ms. Coarsening to four query stripes and four KV ranges would require at least 131,072 FP32 accumulator words for the largest fully visible rectangle, beyond the CTA's combined register and shared-memory capacity. These estimates apply to a separate global reduction after the main kernel. [Ownership, live accumulators and traffic model](fa4_ordinary_5070/medium_causal_owner_budget.tar.gz)

## Preceding bidirectional tile release

Source `ef08efa4335d2910` qualifies **4/25 whole-training workloads**. It extends the smaller forward tile to packed B16 bidirectional D128 on the 36-SM 5070. It covers eight query heads with two or eight KV heads, query and key bounds from 1,280 to 2,048 and 16,384–22,528 tokens on each side. Against the preceding RTX source, six paired blocks improved whole-training elapsed time on each of the two release workloads. All **51 GPU attention tests passed on each of Torch 2.14.1 and 2.15.0**, including CUDA graph replay with changed offsets for both bidirectional head layouts. [Controlled RTX comparison and neighbors](fa4_ordinary_5070/medium_bidi_forward_screen_5070.tar.gz) · [GPU test reports and reproduction commands](fa4_ordinary_5070/bidi_tiles_validation_5070.tar.gz)

| B16 2K bidirectional | Training speedup over previous RTX | Forward speedup over faster FA2/FA4 | Training speedup over faster FA2/FA4 | Training blocks ≥1.20× |
|---|---:|---:|---:|---:|
| MHA128 | 1.0173× | 1.022× | 1.010× | 0/6 |
| GQA128 | 1.0066× | 1.013× | 0.993× | 0/6 |

The public comparator uses the faster of FA2 and pinned FA4 within each paired block. It includes preprocessing, all three gradients and conversion. [Three-backend timings and FP32 errors](fa4_ordinary_5070/release_bidi_tiles_changed.json)

The four short cases passed all six whole-training blocks against the faster reference. Median speedups were 1.346× for dense MHA64, 1.321× for packed detector MHA64, 1.435× for short packed GQA128 and 1.259× for skewed packed GQA128. This source has full-training comparator measurements for six workloads. [Short-case receipts](fa4_ordinary_5070/release_bidi_tiles_short.json)

Three 8K bidirectional forward workloads qualify for the 95% arithmetic exception in all six blocks of two independent RTX-only runs. Fresh confirmation medians were 95.52% (MHA64), 95.56% (GQA64) and 95.94% (GQA128). The full-training scores for these three still need a qualifying public backward path. [Initial capacity measurements](fa4_ordinary_5070/release_bidi_tiles_forward.json) · [Independent confirmations](fa4_ordinary_5070/release_bidi_tiles_forward_confirm.json)

An isolated public-dispatch candidate (`c6248d8ba127e569`) also qualifies 8K bidirectional **MHA128 forward** through arithmetic capacity. With 64 query rows per tile it reached **96.48%** median (96.40–96.49% across six blocks). The current 128-row tile used about 3% more SM cycles. On a sustained single-context comparison, however, the 64-row forward ran at 1.712 GHz versus 1.785 GHz for 128 rows, took 1.2% longer, and lost all six elapsed-time blocks. Median full-training throughput was 1.0008× the default. Separate-context replay gave 0.9871× training throughput. The asymmetric neighbor gained 2.4% in training. The changing-offset graph regression and all ten dispatch checks passed on both Torch versions. The release retains the faster forward default on this laptop. The 96.48% exemption belongs to the isolated candidate, which required no external comparator. A separate four-block 4K bidirectional GQA64 forward screen favored its ordinary tile in all blocks (94.20% median capacity versus 90.74% for the alternative). [RTX-only capacity receipt, both timing designs, replay tests and candidate patch](fa4_ordinary_5070/long_mha128_forward_5070.tar.gz)

### Backward helper budget on the bidirectional tile release

The following measurements use the same captured public training graph and the same tensor addresses in all four modes. The enabled graph computes O/dQ/dK/dV. Skipping preparation leaves a stale FP32 dQ accumulation. Skipping conversion leaves the public dQ untouched. The three disabled modes quantify how much time a correct implementation would have to save. The calibration measured 508.00 dense BF16 FLOPs per SM cycle.

| 8K bidirectional | Complete training | Skip preparation | Skip dQ conversion | Skip both | Share of observed helper cost to remove for 5/6 |
|---|---:|---:|---:|---:|---:|
| MHA64 | 93.50% | 94.68% | 94.34% | 95.55% | 75.4% |
| GQA64 | 93.37% | 94.53% | 94.11% | 95.28% | 86.1% |
| GQA128 | 93.18% | 94.34% | 94.03% | 95.12% | 95.9% |

No single-helper omission reached 95% in any block. Omitting both exceeded 95% in all six blocks for each workload. Reenabling both helpers restored all four outputs after they were poisoned, with maximum FP32 relative L2 error 0.00241. The last column uses the fifth-best paired cycle budget and assumes that a new implementation preserves the observed math-kernel costs. MHA64 has the most room for a replacement. [Per-SM samples, restored numerics, 5060 control and budget calculation](fa4_ordinary_5070/helper_elision_laptops.tar.gz)

For the 8K bidirectional D64 workloads, even making preparation free would leave the fifth qualifying block needing another 68.6 µs for MHA and 101.4 µs for GQA. The 5070 counter reports a 20 MiB maximum persisting L2 allocation. If it saves a full 20 MiB read in gradient conversion at 340 GB/s, and cached bytes cost zero time to serve, the saving is 61.7 µs. Applied separately to the six observed clock intervals, the projection clears 95% in 3/6 MHA blocks and 0/6 GQA blocks. A conversion-only cache window therefore falls short under these assumptions. Changes to main-kernel time or other memory traffic would require separate evidence. [Per-block projection and reproduction script](fa4_ordinary_5070/d64_persisting_l2_budget.tar.gz)

Optimizing only the longest sequence in the 8K D64 batch also falls short in a token-proportional model of preparation and conversion time. For each measured block, take the cycle difference between the complete graph and the graph with both helpers disabled. Credit a candidate with that difference multiplied by the fraction of query tokens it handles, assuming it eliminates all helper work on those tokens and leaves the main kernels unchanged. Covering the three longest sequences would clear 95% in 0/6 MHA64 blocks. Covering the four longest (15,872 of 20,480 tokens) would clear it in 6/6. GQA64 requires the six longest (17,664 tokens) for 5/6; the five longest yield 0/6. These are modeled break-even points. [Packed lengths and paired cycle measurements](fa4_ordinary_5070/helper_elision_laptops.tar.gz)

The first implementation tested against this measured MHA64 budget replaced both standalone helpers. Three producer warps prepared row statistics and FP32 dQ in 128-row chunks, and the last KV panel converted each 512-row stripe. Correctness passed on canonical, unequal and empty segments (worst FP32 relative L2 error 0.002412). The valid training graph used 43.64 million mean SM cycles per replay versus 39.20 million for the ordinary release. Median capacity fell from 93.26% to 83.77% and median latency rose from 16.91 to 18.92 ms. The ordinary release won all six blocks. [Kernel patch, raw cycles and numerical checks](fa4_ordinary_5070/demand_stripe_mha64_5070.tar.gz)

A later 8K bidirectional MHA64 probe measured the cost of doing both helpers once per row while the existing main kernel ran. Three otherwise unused warps computed row statistics, cleared a private FP32 accumulator, and converted an independent valid gradient for another head. A device scalar selected the loaded or no-op path in the same binary and graph. The fifth-best block added **501,073 mean SM cycles** to main backward, over three times the modeled **160,410-cycle** budget for a schedule with helpers at twice their native duration. No block fit the budget. Median added time was 285 µs. In separate single-launch captures, L2 traffic rose from 3.121 GB to 3.289 GB and issued BF16 arithmetic was identical. Public numerics and the auxiliary outputs passed with changed offsets. The measured cost rules out the proposed persistent schedule with this assignment of helper work. [Matched controls, counters, row mapping and scheduling model](fa4_ordinary_5070/once_per_row_helpers_5070.tar.gz)

On 8K bidirectional GQA64, assigning query rows to four cooperating CTAs would make each dQ final in its owner. Only 512 of 20,480 key rows would also complete dK/dV within a single cluster. The modeled separate merge must read 373.69 MB of FP32 partials. After crediting the full L2 cache, its required DRAM reads take at least 886 µs at peak bandwidth. With unchanged main throughput the measured training graph leaves 54–60 µs. At full nominal tensor throughput, using the observed whole-graph clocks for the merge, the projection reaches 94.60–94.96% across six blocks. This is a bound for a separately launched merge. [CPU model, geometry and 5070 inputs](fa4_ordinary_5070/gqa64_query_cluster_budget.tar.gz)

## Preceding causal D128 release

Source `6fd3e0eb344c7797` qualifies **4/25 full-training workloads**. It changes two packed B16 causal D128 workloads on the 36-SM RTX 5070 Laptop. Their improvements over the previous RTX implementation and their scores against FA2/FA4 come from separate sets of paired measurements.

| 2K workload | Change | Paired speedup against preceding RTX source | Paired training speedup against faster FA2/FA4 |
|---|---|---:|---:|
| GQA128 | 64-query-row forward tile | 1.070× forward, 1.016× training | 1.029× (0/6 at 1.20×) |
| MHA128 | Final dQ conversion inside backward | 1.022× training | 0.986× (0/6 at 1.20×) |

The GQA128 forward selects four warps covering 64 rows for B16, eight query and two KV heads, query and key bounds of 1,536–2,048, and 16,384–22,528 tokens on each side. The six-block comparison used the public graph with a forced tile. Two rectangular neighbors with different length distributions gained 1.077× and 1.115× in forward and 1.020× and 1.025× in training. Three other neighbors already selected the smaller tile under the previous policy. The integrated public forward measured 1.055× the faster external reference on the release workload. [Forward tile screen, nearby shapes and FP32 checks](fa4_ordinary_5070/medium_gqa_forward_5070.tar.gz) · [Integrated three-backend timings](fa4_ordinary_5070/release_medium_stripe_changed.json)

The MHA128 backward accumulates dQ in FP32 as before. Every participating KV panel publishes its updates once per 256 query rows. The last panel to arrive scales dQ and writes BF16 directly. Live query and key offsets determine how many panels contribute to each stripe under bottom-right causal masking. A device kernel resets the counters at each replay and zeroes output stripes with no contributors. The optimization uses the existing ordinary packed MHA128 causal-warp dispatch, contiguous aligned dQ, and unsplit KV ownership. On the release lengths, 4,736 arrivals elected 688 final writers. In the independent-context prototype screen all six training blocks improved in elapsed time and cycles. [Kernel experiment and per-SM cycle records](fa4_ordinary_5070/causal_stripe_5070.tar.gz)

The integrated MHA128 kernel won all six sustained blocks against the previous RTX source (1.022× by elapsed time, 1.025× by cycles). Its rectangular and 1,024-row-bound neighbors gained 1.029× and 1.032× in elapsed training time, each in four of four blocks. All **49 GPU tests passed on each of Torch 2.14.1 and 2.15.0**. Two simultaneous callers also replayed independent CUDA graphs 24 times each with changing offsets and poisoned outputs. Maximum relative L2 error across O/dQ/dK/dV was 0.00276. [Integrated patch, paired samples, JUnit reports and concurrent replay check](fa4_ordinary_5070/medium_stripe_integrated_5070.tar.gz)

The four short training passes were dense MHA64 (1.345×), packed detector MHA64 (1.326×), short packed GQA128 (1.439×) and skewed packed GQA128 (1.268×). The detector case cleared five of six blocks on the first run and all six at 1.323× in the fresh confirmation. The three exempt 8K bidirectional forwards also passed six of six in both RTX-only runs. Confirmation medians were 95.53% for MHA64, 95.54% for GQA64 and 95.92% for GQA128. The other nineteen workloads have no full-training receipt on this digest. [Short cases](fa4_ordinary_5070/release_medium_stripe_short.json) · [Detector confirmation](fa4_ordinary_5070/release_medium_stripe_short_confirm.json) · [Forward capacity](fa4_ordinary_5070/release_medium_stripe_forward.json) · [Forward confirmation](fa4_ordinary_5070/release_medium_stripe_forward_confirm.json)

The same smaller forward tile also helped 2K bidirectional MHA128 and GQA128 in a four-block screen on this release. Forward gained 1.052× and 1.042× by elapsed time, respectively. Training gained 1.017× and 1.010×, each in all four blocks. Uniform 1,280-row and unequal-length 2,048/128 neighbors also gained 0.7–3.1% in whole training. The causal MHA128 control already selected 64 rows. An isolated candidate then enabled both bidirectional shapes through ordinary public dispatch. Against the integrated release it gained 1.0173× on MHA128 and 1.0066× on GQA128 in whole-training elapsed time, with six wins in six sustained blocks for each. The subsequent source above includes this patch. [Candidate receipt and control](fa4_ordinary_5070/medium_bidi_forward_screen_5070.tar.gz)

## Preceding diagonal-warp release

Source `f276a3d988fd18ae` qualified **4/25 full-training workloads**. On the 5070 it selects a backward kernel that skips fully masked warps for ordinary packed B16 causal MHA128 in the medium sequence-length range. Against the previous RTX source, six warmed, interleaved blocks measured a **1.017× median elapsed speedup** on B16 2K causal MHA128 (six wins), with 1.017× by cycles. A shorter alternating-order screen had an elapsed ratio of 0.985× despite fewer cycles in eight of eight blocks. Its average SM clocks differed by as much as 0.55 GHz between paired arms. [Sustained and short comparisons, GPU tests and dispatch checks](fa4_ordinary_5070/diagonal_d128_release_5070.tar.gz) · [Integration patch and 5060 validation](fa4_ordinary_5070/diagonal_d128_integration.tar.gz)

| Workload | Median paired training speedup over the faster reference | Blocks at or above 1.20× |
|---|---:|---:|
| Dense MHA64, 257 rows | 1.301× | 6/6 |
| Packed detector cross-attention, MHA64 | 1.326× | 6/6 |
| Short packed causal GQA128 | 1.442× | 6/6 |
| Skewed packed causal GQA128, [1, 1,024] | 1.251× | 6/6 |
| B16 2K causal MHA128 | 1.035× | 1/6 |

On the changed workload, median training latencies were 6.54 ms for RTX, 6.82 ms for pinned FA4 and 7.88 ms for forced Torch FA2. The 1.035× score uses the faster reference separately within each block. The other twenty workloads had no fresh full-training score on this digest. The three-backend check remeasured the changed workload and the four previously qualified short cases. All 46 GPU attention tests passed on each supported Torch version. The 5070 dispatch and numerical checks exercised eleven cases. The new kernel was selected for the release shape and the rectangular lower end of its range. [Short-case qualification](fa4_ordinary_5070/release_d128_short.json) · [Changed workload](fa4_ordinary_5070/release_d128_target.json)

The three previously saturated 8K bidirectional forward cases each cleared 95% in six of six blocks in **both** fresh RTX-only runs. First and confirmation medians were 95.52% and 95.51% for MHA64, 95.53% and 95.56% for GQA64, and 95.92% and 95.94% for GQA128. Their forward comparison queue is closed. The two D64 main-backward confirmations below were measured on the preceding source. [Forward capacity](fa4_ordinary_5070/release_d128_forward.json) · [Independent confirmation](fa4_ordinary_5070/release_d128_forward_confirm.json)

## Previous release score and diagnosis

The integrated 5070 implementation (source digest `f5aca32c6813d502`) clears **four workloads through speedup**. Five measured workloads fall below the speedup threshold. The other sixteen have historical comparator baselines, with no repeated three-backend run on this source. [Short workloads](fa4_ordinary_5070/medium_smoke.json) · [Packed B16 workloads](fa4_ordinary_5070/medium_packed.json) · [Fresh skewed-case confirmation](fa4_ordinary_5070/medium_skew_confirm.json)

| 5070 workload | Median paired training speedup over the faster reference | Blocks at or above 1.20× |
|---|---:|---:|
| Dense MHA64, 257 rows | 1.324× | 6/6 |
| Packed detector cross-attention, MHA64 | 1.326× | 6/6 |
| Short packed causal GQA128 | 1.449× | 6/6 |
| Skewed packed causal GQA128, [1, 1,024] | 1.259× and 1.248× | 6/6 and 6/6 |
| Dense causal GQA128, 1,536 rows | 0.995× | 0/6 |
| B16 2K causal MHA64 | 1.006× | 0/6 |
| B16 2K causal GQA64 | 1.046× | 0/6 |
| B16 2K causal GQA128 | 1.014× | 0/6 |
| B16 4K bidirectional MHA128 | 0.995× | 0/6 |

All 45 attention tests passed on both Torch 2.14.1+cu132 and 2.15.0+cu132 on the 5070. They include captured B16 MHA and GQA backward with changing query and key offsets. Every timed release workload also passed the independent FP32 comparison for the output and all three input gradients. [Per-stack test results](fa4_ordinary_5070/medium_validation.json)

### Arithmetic capacity

For the five unqualified workloads with `f5aca32c6813d502` measurements from all three backends, the table gives the uniform reduction required to qualify on the observed fifth-best block. For speed, the reduction applies to RTX elapsed time with both reference times fixed. For arithmetic capacity, it applies to RTX cycles with useful work fixed. The columns come from separate runs and serve to prioritize experiments. [Speed blocks](fa4_ordinary_5070/medium_packed.json) · [Dense speed blocks](fa4_ordinary_5070/medium_smoke.json) · [Cycle blocks](fa4_ordinary_5070/capacity.json)

| Unqualified workload | RTX time cut for 1.20× | RTX cycle cut for 95% capacity |
|---|---:|---:|
| B16 2K causal GQA64 | 13.50% | 20.68% |
| B16 2K causal GQA128 | 17.56% | 25.06% |
| B16 2K causal MHA64 | 17.89% | 22.62% |
| B16 4K bidirectional MHA128 | 18.07% | 6.30% |
| Dense causal GQA128, 1,536 rows | 18.91% | 20.57% |

On the 2K causal GQA64 case, a six-replay trace measured 681 µs forward, 1,764 µs main backward, 231 µs preparing scratch and row statistics, 136 µs converting dQ, and 0.9 µs sorting the packed batch. The two helper kernels consumed 13.0% of the summed median kernel time. Separate counters measured 86.51% useful arithmetic capacity in forward and 82.62% in the main backward. Issued tensor work exceeded useful work by 5.55% and 10.14%, respectively. The 13.50% comparator deficit comes from the release timing blocks, with different clock histories from this trace. [Phase timings, tensor counters and oracle](fa4_ordinary_5070/medium_gqa64_profile.tar.gz)

On the 5060, a causal KV suffix could start its backward work while another stream prepared earlier query rows that the suffix never touches. It used the 5070's Q32 tile and sorted-batch layout. The trace measured 143 µs of overlap, while the suffix main took 492 µs during overlap versus 397 µs when serialized. Whole training gained 0.7% by cycles against native preprocessing and reached 0.999× against the same unsplit Triton preprocessing. Captured rectangular and empty-segment cases passed the FP32 oracle. [Four-arm experiment and traces](fa4_ordinary_5070/causal_suffix_prep_5060.tar.gz)

The RTX-only sweep covered all 21 workloads still open after speedup qualification. It calibrated dense BF16 MMA at **508.02 FLOPs per SM cycle** on the same 36-SM 5070. The scorer uses all SMs' hardware cycle intervals for each public replay block. None of the 21 full training graphs reached 95% in any of the six blocks. The three closest were the bidirectional 8K packed profiles below. The four workloads already qualified by speedup skipped this sweep. [All raw capacity blocks, calibration and numerical checks](fa4_ordinary_5070/capacity.json)

Median whole-training capacity on that source varied most with the length distribution and mask. Both 2K and 8K batches hold 20,480 tokens. The 8K distribution concentrates more tokens into a few long sequences. The 4K profile holds 49,152 tokens, and the four filled cells cover its established workloads. The separate dense 1,536-row causal GQA128 case reached 75.57%. [Per-block training and forward measurements](fa4_ordinary_5070/capacity.json)

| Batch-16 profile | MHA64 | GQA64 | MHA128 | GQA128 |
|---|---:|---:|---:|---:|
| 2K bidirectional | 84.42% | 83.25% | 82.85% | 82.78% |
| 2K causal | 73.77% | 75.64% | 72.74% | 72.23% |
| 4K bidirectional | — | 89.68% | 89.04% | — |
| 4K causal | 81.73% | — | — | 81.69% |
| 8K bidirectional | 93.72% | 93.45% | 92.14% | 93.13% |
| 8K causal | 86.50% | 86.67% | 86.98% | 87.38% |

| B16 bidirectional workload | Forward capacity | Training capacity |
|---|---:|---:|
| 8K MHA64 | 95.55% | 93.72% |
| 8K GQA64 | 95.60% | 93.45% |
| 8K GQA128 | 96.06% | 93.13% |
| 4K all-long MHA128 | 91.47% | 89.04% |

Forward exceeded 95% in six of six blocks on each of the three 8K workloads. The two borderline D64 results also passed all six blocks in a fresh process, at 95.52% for MHA64 and 95.56% for GQA64. These three forward phases are exempt from further speedup tuning. The training gate includes backward and its helper kernels. At fixed useful work, reaching the gate in five of six blocks would require cutting full-training cycles by 1.37% for MHA64 and 1.63% for GQA64 in the first run, or 1.93% and 2.19% in the fresh run. [Independent confirmation](fa4_ordinary_5070/capacity_confirm.json)

The 8K bidirectional D64 main backward kernels also qualify for the arithmetic exception. Each exceeded 95% on **12 of 12 launches** across two independent processes. MHA64 had six-launch medians of 95.537% and 95.549%, with a minimum of 95.516%. GQA64 had medians of 95.149% and 95.129%, with a minimum of 95.111%. Each launch performed 477.587 billion useful BF16 FLOPs. The measurement uses elapsed cycles summed over all SMs. Baseline tuning for those two training graphs now focuses on the time spent preparing row statistics and scratch and converting gradients. [Initial backward counters](fa4_ordinary_5070/bidi_8k_bwd_counters.tar.gz) · [Fresh launch counters and reproduction](fa4_ordinary_5070/bidi_8k_d64_bwd_confirmation.tar.gz)

The remaining 8K bidirectional MHA128 main backward on source `f276a3d988fd18ae` reached 94.315% median useful capacity. All six warmed launches measured between 94.301% and 94.325%. Each launch performed 955.174 billion useful BF16 FLOPs for the same packed length vector as GQA128. No launch reached the exemption threshold. [Raw counters, calibration and FP32 check](fa4_ordinary_5070/bidi_8k_mha128_bwd_counters.tar.gz)

On the 5070, preparing backward statistics and converting dQ took 367 µs combined for 8K bidirectional MHA64 and 380 µs for GQA64. The MHA helpers reached 87.6% and 90.1% of peak sustained DRAM throughput. Holding clocks and memory traffic fixed, perfect DRAM utilization in that capture would save about 40 µs. A four-head helper layout saved 2–4 µs in isolated tests. Whole-training capacity on that candidate was 93.37% for MHA64 and 93.08% for GQA64. [Counters, clocks, candidate source and raw samples](fa4_ordinary_5070/backward_overlap.tar.gz)

Overlapping preprocessing and conversion with the main backward kernel of an adjacent head group also fell short. On 8K bidirectional MHA64, two, four and eight groups achieved 0.907×, 0.971× and 0.983× the existing public training throughput in eight paired timing blocks. The eight-group graph grew from four kernels to 25. Eager and captured outputs and gradients passed the FP32 check. On the 5060, issuing the dQ clear on another stream yielded 1.001× for MHA64 and 0.999× for GQA64 by paired cycles. [Stream schedules and samples](fa4_ordinary_5070/backward_overlap.tar.gz)

A separate 5060 test cleared the reusable FP32 dQ workspace while converting the previous backward result. Each captured graph owned its buffer, and eager backward used a private buffer per stream. On 8K bidirectional MHA64, this saved 113 µs in preprocessing and added 232 µs to conversion. Whole training lost all six paired cycle comparisons (0.9944× median). The 42.125 MiB workspace returned to zero after every checked replay. Changed offsets, two concurrent graphs and repeated eager backward on separate streams passed the FP32 oracle with maximum relative L2 error 0.00240. [Implementation, paired timings and traces](fa4_ordinary_5070/dq_clean_consume_5060.tar.gz)

A separate 5060 experiment measured the window in which a dependent grid could start after the predecessor’s final CTA entered. Across 12 samples on 8K bidirectional MHA64, the maximum interval was 10.69 µs for preparation and 28.61 µs for main backward. Even adding both maxima gives only 39.30 µs (0.18% of the measured 5060 training graph). A one-warp helper was resident on every SM during forward and preparation. Backward completed approximately its standalone duration after helpers began exiting. Concurrent per-SM main-kernel entry times were unavailable. [CTA timestamps, resource counts, control and FP32 checks](fa4_ordinary_5070/mha64_programmatic_handoff_5060.tar.gz)

Moving the 8K MHA64 dQ clear into forward retained 42.1 MiB of scratch from forward until backward. The 5070 trace captured an 83–88 µs clear on each of three replays. Only 5–29 µs overlapped forward. Across six sustained training blocks the candidate reached 0.997× by elapsed time and 0.9996× by cycles against the release. All four tensors passed the FP32 oracle. [Paired samples, early-clear source and graph traces](fa4_ordinary_5070/forward_dq_clear_5070.tar.gz)

On 8K bidirectional GQA128 the main backward achieved **94.84% useful BF16 capacity** in a single Nsight Compute capture. The tensor pipe was active 95.10% of cycles and 99.93% of issued FLOPs served valid pairs. This kernel remains below the useful-arithmetic threshold. Across six separate Systems replays, median prep and conversion took 472 µs and 332 µs. At the release block clocks, training would need about 780–806 µs less per replay to reach 95%. [GQA128 counters, times and calculation](fa4_ordinary_5070/bidi_8k_gqa128_counters.tar.gz)

On the same 8K bidirectional GQA128 workload, the TMA producer published each Q tile before waiting to reuse the dO buffer. The public training graphs used the same grid, 168 registers per thread, 100,352 bytes of dynamic shared memory and one resident CTA per SM. Across six RTX-only blocks the median ratio was 1.00005× by cycles (three wins) and 0.991× by elapsed time (two wins). FP32 checks passed, including captured replay with changed and empty segments. A separate trace added 1.33% to median whole-training cycles, exceeding its 0.5% perturbation limit, so it cannot establish the share of ordinary training spent waiting for those operands. A separate consumer release change produced byte-identical device binaries on the dynamic layout. [Generated code, schedules and patches](fa4_ordinary_5070/bidi_gqa128_producer_offline.tar.gz) · [Paired 5070 samples, numerics and trace controls](fa4_ordinary_5070/bidi_gqa128_producer_5070.tar.gz)

On this same GQA128 workload, three spare producer warps computed the softmax row statistics inside the main backward kernel. Each KV tile then recomputed the dot product of output and output-gradient rows, averaging 35.6 evaluations per row. Against a control that loaded the prepared statistics, recomputing increased L2 traffic from 6.07 GB to 9.03 GB and reduced the main kernel's useful arithmetic capacity from 94.63% to 44.84%. Against the public release, training achieved 0.646× elapsed throughput in eight paired blocks. The control reached 0.998× the release by cycles. Both passed the FP32 checks. [Kernel patches, public timings and hardware counters](fa4_ordinary_5070/producer_stats_5070.tar.gz)

Converting dQ inside the main backward gave a small gain on 8K bidirectional GQA128. KV tiles first accumulate each 512-query-row stripe in FP32. The last CTA to finish that stripe converts it to BF16. In six sustained 5070 training blocks against the release, the median speedup was **1.0107× by cycles** (six wins) and **1.0039× by elapsed time** (five wins). Median useful training capacity rose from 92.76% to **93.73%**, with no block reaching 95%. The 5060 also used fewer cycles in two independent runs, and graph replay passed with changed offsets and empty query or key segments. This implementation remains experimental. [Patch, both laptops' timings and numerical checks](fa4_ordinary_5070/stripe_dq_conversion.tar.gz)

For the same 8K bidirectional GQA128 workload, a CPU model rotated the order in which KV panels visit 512-row query stripes. The best median projection across the tested phase counts, CTA speed variations and conversion costs saved 0.23% of main backward time, or about 0.16% of training. The model also showed that sixteen phases expand the simultaneous Q/dO/dQ working set for one 32-row step from 32 KiB to 512 KiB. This projection did not justify a GPU trial. [CTA model, input counters and sweep](fa4_ordinary_5070/bidi_gqa128_cyclic_model.tar.gz)

On the 5070, resident CTAs also tried preparing each GQA128 stripe once inside backward. The elected CTA initialized dQ and computed its row statistics. A second version used three producer warps to prepare later stripes while consumer warps processed earlier rows. Both passed FP32 checks with live unequal and empty segments. The second version improved median cycles by 0.52% against stripe conversion alone, but median elapsed time increased by 1.2%. Its six whole-training blocks ranged from 93.78% to 94.28% capacity. The fifth-best was 94.03%. [Both implementations, synchronization analysis and raw blocks](fa4_ordinary_5070/demand_stripe_prep_5070.tar.gz)

A follow-up on the 5060 used the first KV panel to initialize dQ, compute row statistics and reset the conversion counters. It passed FP32 and changed-offset checks, including sequences with 0, 1, 128 and 129 keys. The two 64-key halves of the first panel took 1.662 ms combined, and their dK/dV merge took another 124 µs. Against stripe conversion alone, training used more cycles in five of six blocks and took 2.1% longer in median elapsed time. The full 128-key Triton tile exceeded the available shared memory. [First-panel implementation, timings and traces](fa4_ordinary_5070/first_panel_stats_5060.tar.gz)

Grouping sequences on separate CUDA streams gave measurable overlap on 8K GQA128. Four groups took views of the live Q/K offset arrays and wrote into disjoint regions of the existing gradient buffers. The graph passed the FP32 oracle after changing offsets and moving the longest sequence to a different group. Across three traced replays, 369–371 µs of helper execution overlapped main kernels. Across eight paired training blocks, the candidate used more cycles and took more time in every block (median speed ratios of 0.997× by cycles and 0.968× by elapsed time). [Sequence grouping patch, replay and trace](fa4_ordinary_5070/sequence_groups_5070.tar.gz)

An 8K MHA64 experiment removed both the global dQ zero fill and final conversion. Three grids processed the first, interior and last KV panels in order. The first wrote FP32 dQ directly, the interior accumulated into that buffer, and the last added its partial and wrote scaled BF16 dQ. The longest sequence used two query stripes per endpoint. All eight paired blocks used more cycles than the release (median ratio 0.987×). The endpoint grids took 941 µs combined, with 115 µs still spent on row statistics. The candidate measured 91.97% training capacity against 93.25% for the release in that run. It passed the FP32 oracle, including replay with empty and changed sequence lengths. [Implementation and measurements](fa4_ordinary_5070/ordered_panels_5070.tar.gz) · [Panel work and break-even calculation](fa4_ordinary_5070/dq_panel_budget.tar.gz)

## Short attention

The small D64 backward tile covers 32 query rows and 64 keys with four consumer warps and two Q/dO stages. For packed causal GQA128, two sequences with host bounds up to 1,024 rows per sequence can also use the query-split backward above the old 1,024-token batch limit. For dense D64 MHA, 32 query rows and two consumer warps in forward gave the additional margin needed for the 257-row workload. The earlier backward-only change cleared the dense threshold in five of six blocks and then four of six in a separate run. [Backward-only trial](fa4_ordinary_5070/short_training.json) · [Independent confirmation](fa4_ordinary_5070/short_dense_confirmation.json)

On the integrated forward/backward candidate, dense MHA64, packed detector MHA64, short packed GQA128, and packed GQA128 with lengths [1, 1,024] all cleared the goal in six of six blocks. The corresponding median training ratios were **1.317×, 1.321×, 1.447× and 1.259×**. Dense causal GQA128 at 1,536 rows reached 1.006×. The all-long B16 bidirectional MHA128 sentinel reached 0.991×. Each public workload passed the independent FP32 output and gradient gates. The forward benefit was shape-dependent. In a separate neighborhood screen on dense B2, the two-warp forward was faster on Q lengths 257–288 near 256 keys, but slower at Q=K=384. [Five-case candidate](fa4_ordinary_5070/native32_smoke.json) · [Long sentinel](fa4_ordinary_5070/native32_long.json)

The 36-SM dispatch was subsequently narrowed to exclude adjacent shapes where the smaller forward slowed down. On this source, dense MHA64 reached 1.320×, detector MHA64 1.308× and short packed GQA128 1.439×, each in six of six training blocks. The [1, 1,024] case measured 1.178× with zero qualifying blocks despite selecting the same kernel as the earlier pass. That earlier source missed the sustained criterion. All 43 attention tests passed separately on Torch 2.14.1+cu132 and 2.15.0+cu132. [Restricted dispatch timings](fa4_ordinary_5070/restricted_smoke.json) · [Test cases and neighborhood measurements](fa4_ordinary_5070/short_validation.json)

A separate 16-block diagnostic on skewed packed GQA compared the existing kernel with adaptive query splits and compact device-side KV tile enumeration. The existing two-way split reached 1.251× pinned FA4 on [1, 1,024] and 1.245× on [112, 920]. Compact enumeration was neutral on the release shape. Adaptive splits increased typical training latency from 242 µs to 260–287 µs. All variants passed the independent FP32 gradient checks. The earlier restricted-source score retains its slower six-block result. [Raw results and experiment source](fa4_ordinary_5070/skew_gqa_5070.tar.gz)

For the same [1, 1,024] boundary case, Nsight measured 7.30 µs preparing the row statistics and gradient scratch, and 4.74 µs converting the completed gradients. Device-indexed replacements eliminated unused batch planes and combined dK/dV conversion. They saved 0.42 µs across public training on the release shape and cost 0.36 µs on [112, 920]. The existing helpers remain in use. [Phase times, helper kernels and replay checks](fa4_ordinary_5070/short_aux_5070.tar.gz)

For the 1,536-row dense causal GQA128 case, splitting forward across two or four groups of keys also lost all eight paired 5060 timing blocks. The one-, two- and four-split forward medians were 173, 246 and 245 µs. Their training medians were 691, 731 and 767 µs. A rectangular neighbor with 1,280 queries and 1,472 keys showed the same direction. All three paths passed the output and gradient oracle. [Source and paired samples](fa4_ordinary_5070/backward_overlap.tar.gz)

A 5060 dense control used native cuDNN 8:2 GQA. At 1,536 causal rows, full training took 745 µs with cuDNN and 650 µs with RTX, including contiguous outputs and all gradients. Rectangular bottom-right alignment required padding or slicing the queries and passed the FP32 checks in both orientations. A CuTe variant folded two query heads per group while retaining two physical KV heads. It reached 1.001× elapsed training throughput at the existing tile size and 0.844× when doubling the CTA count. [Dense GQA control, partial head folding and numerics](fa4_ordinary_5070/dense_gqa_controls_5060.tar.gz)

For the same dense causal GQA128 workload, a 5060 experiment split the four query heads across CTAs on the first nine KV panels and gave one CTA ownership of all four on each of the final three. Those panels wrote dK/dV directly in BF16. The backward grid shrank from 96 to 78 CTAs and the dK/dV scratch allocation from 3 to 2.25 MiB. Whole training measured 0.9986× by cycles and 0.9940× by elapsed time across eight paired blocks. Output and the prefix and suffix gradient regions passed the FP32 checks. This result did not justify timing the 5070. [Mixed ownership, measurements and FP32 checks](fa4_ordinary_5070/dense_adaptive_head_split_5060.tar.gz)

## Packed batch scheduling

On 2K causal GQA64, reserving the first KV panel for the final grid allowed that grid to write BF16 dQ and remove the standalone conversion. The additional grid and split dK/dV reductions cost more than they saved. Eight paired 5070 blocks measured 0.952× by cycles and 0.958× by elapsed time against the release. A separate query-owned prototype folded the four Q heads sharing each KV head into one MMA tile and reduced dK/dV within that tile. Two 5060 screens measured 1.009× by cycles and 1.036× / 1.033× by elapsed time. It passed FP32 and changing-offset checks on the 5060. On the 5070 the same design took 3.478 ms versus 3.371 ms for the integrated release. It lost all six sustained blocks, with median ratios of 0.970× elapsed and 0.961× by cycles. [Final KV-panel experiment](fa4_ordinary_5070/causal_k0_5070.tar.gz) · [5060 folded query-owner checks](fa4_ordinary_5070/folded_q_owner_5060.tar.gz) · [5070 folded query-owner check](fa4_ordinary_5070/folded_q_owner_5070.tar.gz)

On 2K causal GQA64, each KV tile handles four query heads. Converting dQ by stripe inside each head's inner loop cost 7.8% in median whole-training cycle throughput on the 5060. Moving the election to the end of the CTA reduced the arrival count from 4,736 to 1,184. It gained 1.58% by cycles on the 5060 release shape and 1.62% on a rectangular neighbor. The same approach gained only 0.23% by cycles and elapsed time on the 5070. Useful training capacity moved from 73.81% to 73.98%. The release keeps its separate D64 conversion. [Per-head stripe trace](fa4_ordinary_5070/causal_gqa64_stripe_5060.tar.gz) · [Grouped conversion on both devices](fa4_ordinary_5070/grouped_dq_conversion_5070.tar.gz)

On 2K causal GQA64, two 5060 backward kernels replaced the per-lane FP32 dQ reductions with an asynchronous 8 KiB global reduction from shared memory. Reusing the dS buffer took 0.901× the ordinary whole-training cycle throughput. Two dedicated buffers took 0.923×. Each lost all six paired cycle blocks with the 5070's Q32 tile geometry. All three kernels kept one CTA per SM, and all passed FP32 and mutable-offset checks. The bulk variants staged another 258 MB of shared stores per replay. Shared-store bank conflicts rose from 22 thousand to over 6.3 million and main-backward tensor-pipe activity fell from 92.8% to 78.7% or 82.1%. [Kernels, disassembly, counters and timings](fa4_ordinary_5070/dq_bulk_reduction_5060.tar.gz)

A CPU schedule model grouped forward query tiles across batches in bands of 256 visible keys. For 2K causal MHA64 and GQA64, the model predicted the same completion time as the existing within-sequence order at one or two CTAs per SM. The corresponding 8K cases saved at most one 64-key panel interval. This ruled out scheduling a GPU experiment based on work balance alone. [Scheduling calculation and randomized rectangular rank checks](fa4_ordinary_5070/causal_forward_band_order.tar.gz)

A CPU simulation reconstructed backward CTA issue order and query-tile counts on the 36-SM GPU. For 2K causal GQA the model predicted 960 to 912 time units after sorting batches, consistent in direction with the measured training gains below. Extending the sort to 8K causal GQA predicted only 0.46% (D64) and 0.23% (D128) main-kernel throughput gains. For dense causal GQA128 at 1,536 rows, swapping the sixth and seventh KV panels reduced an ideal 36-slot schedule from 76 to 72 units. The predicted benefit fell to 1.38% with timing variation and local issue-order jitter, and disappeared with whole-wave reordering. These predictions use modeled CTA durations. [Scheduler reconstruction, assumptions and case results](fa4_ordinary_5070/packed_schedule_model.tar.gz)

For ordinary B16 causal GQA on 36 SMs, backward now reads the current device-side query offsets, sorts sixteen batch IDs by descending sequence length and hands the IDs to the existing packed tile scheduler. The permutation contains 16 int32 values (64 bytes). Ties preserve their input order. The implementation uses this path for H8:2, D64/D128, host Q bounds 1,024–2,048, K bounds 512–2,048 and 8,192–20,480 total tokens on each side. The public deterministic and sink paths use their existing schedules.

| 5070 public training, sort cost included | Median paired speedup over previous RTX | Faster blocks |
|---|---:|---:|
| 2K causal GQA64 | 1.037× | 19/20 |
| 2K causal GQA128 | 1.029× | 15/20 |
| Unequal-length causal cross-attention, D64 | 1.115× | 20/20 |
| D64, already in descending length order | 0.999× | 7/20 |
| D64, all lengths equal | 1.003× | 14/20 |

Both dimensions passed independent FP32 checks at the dispatch limits. CUDA graph replay with fresh offsets covered ties, empty sequences and fully masked query rows. The worst relative L2 error across O, dQ, dK and dV in the guarded-source study was 0.002511. [Measurements, patch and qualification inputs](fa4_ordinary_5070/batch_order_5070.tar.gz)

With batch ordering as the only change following the short-shape dispatch, D64 and D128 2K causal GQA each reached 1.035× the faster public reference. The all-long bidirectional MHA128 case reached 0.991×. Three short cases passed all six blocks, at 1.327× for dense MHA64, 1.327× for detector MHA64 and 1.442× for short packed GQA128. Skewed GQA128 reached 1.181× in median and crossed 1.20× in one block. Dense 1,536-row GQA128 reached 0.990×. All 44 attention tests passed on each supported Torch build. [Packed timings](fa4_ordinary_5070/ordered_packed.json) · [Short timings](fa4_ordinary_5070/ordered_smoke.json) · [Torch verification](fa4_ordinary_5070/ordered_validation.json)

The 5070 also benefits from a smaller D64 TMA backward tile for medium B16 causal workloads. Keeping 128 keys and eight consumer warps while reducing query rows from 64 to 32 improved full training by 1.038× on MHA and 1.023× on GQA. Both won all six paired blocks against the previous RTX implementation. The separate 12-block checks measured 1.061× on nearby ragged MHA, 1.057× on unequal-length GQA, 1.031× on equal-length MHA and 1.020× on equal-length GQA. On the 5060 discovery environment running Torch 2.13, the 2K causal MHA and GQA ratios were 1.032× and 1.020×. Replacing batch ordering with a globally sorted KV worklist on the 5060 produced 1.007× at D64 and 0.992× at D128 with construction cost included. [D64 tile measurements and correctness](fa4_ordinary_5070/medium_tiles.tar.gz) · [Worklist trials](fa4_ordinary_5070/worklist_5060.tar.gz)

Splitting the four heaviest eligible packed KV tiles into separate query ranges addressed a different scheduling cost. Each range accumulated dK/dV in FP32 and the last arriving CTA completed the reduction. The compact schedule added twenty device-side int32 entries to preserve the release launch order for ordinary tiles. On the 5060, paired elapsed speedups against the guarded baseline were 1.0004× for square and 0.9960× for rectangular 2K causal GQA128. Both schedules passed the FP32 checks with mutable packed offsets, including empty sequences. [Source, controls and replay tests](fa4_ordinary_5070/ragged_tail_5060.tar.gz)

## Where the long workloads spend time

Both workloads below pack 49,152 tokens across 16 sequences with lengths between 2,048 and 4,096. The kernel times come from a public RTX training graph profiled with Nsight Systems. The tensor throughput and clock rates come from independent Nsight Compute captures of the corresponding kernels. GPU clocks were unmanaged. The shorter profiled latencies and the order-balanced three-backend release timings were collected in different executions. [Raw counters](fa4_ordinary_5070/summary.json) · [Profiles, calibration source and reproduction scripts](fa4_ordinary_5070/long_profiles.tar.gz)

| B16, D128 | Forward | Main backward | Prep + conversion | Forward / backward dense BF16 FLOPs per SM per cycle |
|---|---:|---:|---:|---:|
| Bidirectional MHA | 13.80 ms | 36.43 ms | 1.97 ms | 472 / 477 |
| Causal GQA | 6.98 ms | 18.41 ms | 2.56 ms | 462 / 477 |

On the 4K bidirectional MHA128 workload, giving the main backward's eight vector FP32 global reductions an L2 evict-last hint left training near parity. The candidate reached 1.0012× by cycles and 1.0033× by elapsed time over six blocks. Individual cycle ratios ranged from 0.9953× to 1.0037×. Both public cubins used 168 registers per thread, and disassembly confirmed that the candidate passed the new policy descriptor to each reduction. Both arms passed the FP32 oracle. [Public cubins, disassembly and timings](fa4_ordinary_5070/dq_l2_retention_5070.tar.gz)

An independent register-only warp-MMA test sustained approximately **508 dense BF16 FLOPs per SM per cycle** on this 5070. Counting the same multiply-accumulate as two operations, the main backward reached about 94% of that rate in both captures. DRAM utilization was 7.9% for bidirectional and 13.6% for causal. Bidirectional backward executed 1.636 trillion tensor operations for 1.615 trillion useful operations. Its padded work accounts for about 1.3% of useful tensor work. [Calibration samples](fa4_ordinary_5070/dense_mma_rate.csv) · [Counted vs useful operations](fa4_ordinary_5070/bounds.json)

At the measured phase clocks, making both phases sustain the calibrated warp-MMA rate while retaining the same tensor work and pointwise phases projects about **1.07×** for either workload. A more optimistic model removes every prep/conversion cost and every padded tensor operation. It projects **1.126× for bidirectional MHA** and **1.230× for causal GQA** relative to the profiled RTX graph. This estimate applies to the current two forward and five backward dense tensor products per visible query/key pair. Different arithmetic counts, clocks and algorithms change the estimate. [Calculation and assumptions](fa4_ordinary_5070/bounds.json)

A separate sustained training run on the 4K bidirectional MHA128 workload measured 2.261 trillion useful BF16 operations per replay. RTX and pinned FA4 each delivered about 456 useful FLOPs per SM cycle. Using the mean sampled clock within each block and a register-MMA calibration of 507.755 FLOPs per SM cycle gives 88.01–90.05% for RTX, with a median of 89.76%. The laptop reported an 80 W power cap early in the public run. RTX and both references slowed as clocks fell. The register-only calibration ran at a higher clock and lower board power. [Training telemetry, windows and calibration](fa4_ordinary_5070/sustained_clocks.tar.gz)

Six 5070 backward candidates included register reuse of K/V, a wider tile enabled by shared-memory reuse, packed FP32 arithmetic, a different launch order and matrix stores. They produced no repeatable broad gain. The second laptop's D64 double-buffer experiment reduced barrier stalls from 18.08% to 17.31%, while tensor-pipe activity fell from 93.36% to 90.30%. Its D128 register-capture and warp-layout variants also failed to speed up both medium and long cases. [5070 screens](fa4_ordinary_5070/long_profiles.tar.gz) · [5060 screens and source](fa4_ordinary_5070/structural_5060.tar.gz)

On the compact 20,480-token B16 profile, changing the forward query tile from 128 to 64 improved isolated forward by 1.074× for causal GQA128 and 1.073× for bidirectional MHA128 on the 5070. The corresponding paired full-training ratios were 1.004× for both. This tile remains an experimental option. [Forward versus training blocks](fa4_ordinary_5070/short_validation.json)

A cuDNN control on the same Torch stack rejected all five packed backward probes, including B16. Its packed unequal-length causal GQA forward failed the bottom-right masking oracle. Dense bidirectional MHA64 passed the numerical checks and took 79.82 µs for training, versus 61.76 µs for pinned FA4. [Control data](fa4_ordinary_5070/vendor_control.json)

An SM100-style experiment folded each group of query heads into the backward query tile on the 5070. It preserved FP32 oracle accuracy, including bottom-right causal masking with unequal lengths and empty sequences. With Q, dO, output, LSE and dQ conversion included, training measured 0.929× the existing RTX path on 2K bidirectional GQA128 and 0.946× on 8K causal GQA128. With free, prepacked operands the estimates were 1.024× and 1.004×. Production retains the current layout. [Probe, masking changes and paired timings](fa4_ordinary_5070/packed_query_backward.tar.gz)

Saving a complete FP32 score matrix to avoid backward QK recomputation would add **4.70 GiB per training layer** for the bidirectional workload, even with ideal ragged packing. The mathematical size is four bytes times eight query heads times the sum of squared per-sequence lengths. An allocation that accommodates every legal CUDA-graph replay under the current token total and per-sequence bound needs up to 6 GiB for this matrix. The ordinary public operator saves Q/K/V, output and LSE instead. A 64 MiB selective cache would cover about 1.33% of these pairs.

Two further 5060 diagnostics examined possibilities within linear memory. Giving one CTA exclusive ownership of each group's KV gradient removed about 0.52 ms of auxiliary work on 8K causal GQA128, but added about 0.79 ms to its main backward kernel in a profiling run. Paired whole-training timing showed a 1.025× median and six wins in ten blocks. In a register-only arithmetic test, interleaving independent packed FP32 multiply-adds with BF16 tensor operations increased median aggregate throughput from 33.74 to 35.58 TFLOP/s. This test omits the operand transfers and reductions an attention kernel would need. [Grouping runs and arithmetic microbenchmarks](fa4_ordinary_5070/auxiliary_5060.tar.gz)

The same head-ownership experiment was repeated on the target 5070. Switching from four backward splits per KV head to one reduced the public kernel count from six to four. It reached 0.9981× whole-training throughput by cycles and 0.9980× by elapsed time in four paired blocks. The release used fewer cycles in every block. Worst FP32 relative L2 across O/dQ/dK/dV was 0.00251. [5070 public graphs and per-SM timings](fa4_ordinary_5070/long_gqa_ownership_5070.tar.gz)

A separate SM120 prototype keeps the existing four-way head split on 8K causal GQA128 and reduces dK/dV in cluster shared memory once per KV panel. Its CPU model removes 259.3 MB of global traffic and adds 125.8 MB of inter-CTA reads per backward. At nine resident four-CTA clusters, the modeled issue time is within 0.1% of ordinary scheduling. At eight resident clusters it rises 12.4%. The dense and packed variants compiled offline. Device numerics, occupancy and speed are unverified. [Kernel patch, offline compiler outputs, model and GPU test harness](fa4_ordinary_5070/kv_panel_cluster_offline.tar.gz)

A 5070 tile microbenchmark tested the operand cost of assigning 24 dK feature columns to the three spare producer warps on 8K bidirectional GQA128. It read actual BF16 Q and dS pairs from shared memory and verified every computed FP32 dK cell. Removing 48 of the original 1,280 warp MMA instructions reduced median cycles per tile from 10,372 to 10,001. Computing the removed columns with packed FP32 FMAs raised the median to 10,846 even when dS was available from the start. Requiring the first two products to finish before the helpers could read dS raised it to 11,363. These timings exclude the real attention epilogue and pool limits. They ruled out integrating this specific lane mapping. A mixed implementation would also have to exclude scalar work from its tensor-core capacity numerator. [Kernel, exact-output check and per-SM samples](fa4_ordinary_5070/dk_strip_5070.tar.gz)

A 5070 experiment saved unscaled FP32 scores for the first 256 keys per query head on dense 1,536-row causal GQA128. The 12 MiB cache grows linearly with the number of queries. To test whether forward emission was worth implementing, the experiment populated it before timing and charged the reads in backward. All outputs and gradients passed the FP32 oracle. The unchanged release was faster in all six sustained blocks, with a release-to-candidate time ratio of 0.985×. Geometry analysis also identified a higher-intensity selective cache at causal tile boundaries. Even with free transfers, that option removes only 0.61% of issued training tensor work on 2K causal GQA128. [Optimistic GPU screen](fa4_ordinary_5070/prefix_score_cache_5070.tar.gz) · [Per-workload cache traffic and arithmetic](fa4_ordinary_5070/score_band_geometry.tar.gz)

## Which larger cases have room to improve?

Direct consumer loads of LSE and dPsum removed two TMA copies per Q tile on B16 2K causal MHA128. Alone this yielded 1.012× by cycles and 1.002× by elapsed time, with four elapsed-time wins in eight blocks. Coupled to the diagonal guard described below, direct loads used more cycles than the guard alone in all six order-balanced blocks (0.981×). The three arms passed the FP32 oracle with the same output and gradient errors. [Direct and combined measurements](fa4_ordinary_5070/direct_stats_5070.tar.gz)

In B16 2K causal MHA128, each consumer warp owns 16 key rows. A D128 backward prototype skips four of the five matrix products when every row owned by a warp is masked. It keeps both dQ feature chunks and the required barriers. On the 5070 the prototype used fewer cycles in all 12 paired training blocks, with a median cycle speedup of 1.017×. Elapsed time improved in eight of twelve blocks, with a median speedup of 1.016×. Applying the existing 508.02 FLOPs/SM-cycle calibration to these blocks gives median useful training capacity of 72.34% for release and 73.65% for the prototype. Output and gradient errors agreed across both arms. The subsequent releases retain the narrow causal MHA128 specialization qualified above. [5070 blocks, oracle and source](fa4_ordinary_5070/diagonal_d128_5070.tar.gz)

On the 5060 the same prototype improved whole-training time by 1.015× and 1.019× in two independent capture orders, with fewer cycles in all 16 paired blocks. A rectangular neighbor including an empty key sequence measured 1.024× and 1.000× by elapsed time. The largest FP32 relative L2 error for any output or gradient was 0.00248. [D128 patch and 5060 timings](fa4_ordinary_5070/diagonal_d128_5060.tar.gz)

Counting the pairs each tile actually computes gives different answers across the workload matrix. On the 2K causal shapes, fully masked 16×16 fragments account for 6.0–7.0% of issued tensor operations across forward and backward. Removing those fragments would save 2.8–3.3% on the 4K causal cases and 2.0–2.4% on the 8K causal cases. On the 8K bidirectional cases, over 99.9% of issued tensor work already serves valid pairs. These are arithmetic counts. An implementation pays for its branches and barriers. [Geometry and scheduling calculations for all 20 packed workloads](fa4_ordinary_5070/packed_geometry.tar.gz)

A D64 backward prototype used separate interior and diagonal loops so warps with 16 fully masked key rows could skip their matrix products while participating in synchronization. On the 5060, the hardware counter for issued BF16 tensor work fell 3.40% on the 2K causal MHA64 trial. On the 5070 with the original 64-query tile, two public training comparisons measured 1.033× and 1.030× against ordinary RTX, with twelve wins in each run. The bidirectional control measured 0.994×. Repeating both capture orders with the smaller 32-query tile gave 0.9999× and 0.9997×. Production uses the smaller tile with its existing main loop. [Prototype and counters](fa4_ordinary_5070/diagonal_guard.tar.gz)

One-level Strassen multiplication applied to all seven products would save one eighth of their tensor arithmetic. Scaling the two profiled bidirectional main kernels by that factor, holding their issue rates constant and assuming free transforms, gives 1.137× whole training. BF16 transforms also lose information that ordinary BF16 MMA retains. For example, multiplying the diagonal matrices with diagonals (1, 2⁻¹⁰) and (0, 2¹⁰) gives a lower-right entry of 1. Rounding transformed operands to BF16 before the half-size products gives 0 in both the standard Strassen and Winograd formulas. The current precision contract rules out deploying those uncorrected transforms.

[Historical whole-training speed for all 25 workloads through source 8033ca69](fa4_training_speed_history.md)
