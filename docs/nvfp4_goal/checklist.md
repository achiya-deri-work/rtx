# NVFP4 goal checklist · 26 December 2026

**Complete for bidirectional encoders, with [three accepted performance exceptions](#accepted-performance-exceptions).** The final exception covers only isolated, single-call D512 output projection forward at 4,096 tokens. The measured miss stays in the scorecard. E32 full-update work is deferred. Fixed-token loss remains a reporting metric.

| Requirement | Result | Evidence |
|---|---|---|
| SiTU-GLU dense and routed, 1.35× per phase | 7/8 dense and 6/10 routed passed with fresh packing. Three more routed shapes passed with optimizer-prepared weights. | [Fresh](coverage.csv) · [Prepared](pair_peak/README.md) |
| Attention projections, 1.35× forward and 1.20× backward | 11/12 forward and 12/12 backward. All QKV and GQA shapes passed both. | [Single and repeated calls](projection_direct/transfer/pipeline/commit/README.md) |
| Packed inference and tuning | Trained D512 and D1024 reached 1.307–1.825× packed MXFP8 across 128–8,192 tokens. The 331M E128 reached 1.092–1.204× across 512–32,768 tokens. | [Dense AdamW](masked_dense/inference.csv) · [Dense Muon](masked_dense/muon_prefill/inference.csv) · [E128](masked_e128/depth8/inference/README.md) · [Reuse](inference_reuse.md) |
| Stabilization | Keep RMS prenorm and QK RMSNorm with no sink. No tested alternative consistently reduced the NVFP4 penalty across optimizers. | [Bidirectional comparisons](masked_e32/stabilization/README.md) · [Earlier ablations](stabilization/README.md) |
| Full training, 1.25× per update | 96/96 active timing groups passed. The tuned replay passed 72/72 groups on both wall and GPU clocks and reused the same seeds. | [Active comparisons](bidi_active.csv) · [Tuned comparisons](tuned_encoders/README.md) |

Across three tuned encoders, two optimizers and three seeds, NVFP4 had lower validation loss and error in all 18 comparisons at equal time. It consumed more training bytes. At equal data, loss was higher in 15/18 comparisons. The [tuned results](tuned_encoders/seeds.csv) compare QKV, O and SiTU in both directions with BF16 attention. The training target excludes startup. [Including setup and compiled kernel reuse](tuned_encoders/deployment/objects/README.md), D512 reached 1.181× AdamW and 1.146× Muon plus AdamW over 1,500 updates.

The delayed causal router and indexed expert experiments remain on the local branch `experimental/causal-qb`. Decoder studies below are historical. The bidirectional qualification makes no autoregressive claims.

## Bidirectional qualification

E32 work is deferred, including the 8K full-update gap. This leaves the existing E32 evidence and thresholds intact.

The revised **1.25× full-update target** applies to bidirectional training against matched MXFP8. All 96 [active timing groups](bidi_active.csv) passed across four models, two optimizers and three seeds. The minimum was 1.2533×. The [earlier scorecard including E32](bidi_targets.csv) passed six of eight combinations. The kernel targets remain 1.35× for both SiTU phases and projection forward, and 1.20× for projection backward. Historical studies retain their original thresholds.

- [x] [D512 at 8K with parallel SiTU backward](masked_dense/refresh/overlap/README.md) reached 1.35874× AdamW and 1.25700× Muon across three 1,500-update runs each. All 24 groups passed. The weakest Muon group reached 1.25330×. The tuner selected the qualified schedule on trial 12 of 32. Both precisions reproduced their own original training and validation histories.
- [x] [D1024 Muon at 8K](masked_dense/refresh/confirm1024/README.md) sustained 1.268× across three 1,500-step runs. All 12 groups passed, with a minimum of 1.26490×.
- [x] [D1024 AdamW at 8K](masked_dense/d1024/seeds.csv) reached 1.397×. [E128 at 32K](masked_e128/README.md) reached 1.346× AdamW and 1.325× Muon. All 36 groups passed.
- **Deferred at user request** · E32 at 8K still misses 1.25×. [Fused residual](masked_e32/stack/residual/README.md) with [BF16 gradient reuse](masked_e32/stack/gradient_reuse/README.md) and [concurrent routing](masked_e32/stack/concurrent/README.md) reached 1.1999× AdamW and 1.1572× Muon on seed 741. No matched timing group reached the target. The remaining gaps are 0.32 and 0.72 ms.
- [D512 O graph boundaries and warp layouts](projection_direct/transfer/pipeline/panels/README.md) measured 1.323× forward at one call and 1.390× across eight on both GPUs. Neither new warp layout won its held-out single-call comparison. Unmarked joint replay reached 1.535–1.610× F+B. Keep the registered schedule and the separate forward gate.
- [D512 O packing code reuse](projection_direct/transfer/pipeline/fold/README.md) tested 46 alternatives per GPU. Only 1 of 16 selected single-call forward groups met 1.35×. All 16 eight-call forward and all 32 backward groups passed. Keep the registered packer.
- [D512 O scale order and selection](projection_direct/transfer/pipeline/burst/README.md) tested 32 schedules per GPU, then compared independent and shared choices. Neither policy passed any of its eight single-call forward groups. Together they passed all 16 eight-call forward groups and all 32 backward groups.

- [D512 O packing and reciprocal](projection_direct/transfer/pipeline/reciprocal/README.md) measured 36 schedules per GPU. All 16 selected and repeat eight-call forward groups and 32 backward groups passed. All 16 single-call forward groups missed. Retain the registered schedule.

- [D512 O launch settings](projection_direct/transfer/pipeline/launch/README.md) confirmed dependency edges and memory preferences through the driver. Selected and repeat forward groups passed 2/16 at one call and 16/16 across eight. All 32 backward groups passed.

- [D512 activation and weight packing](projection_direct/transfer/pipeline/xfirst/README.md) passed 8/8 eight-call forward and 16/16 backward groups. Single-call forward passed 0/8 with fresh weights and 0/8 with separately tuned activation packers and supplied weights.

- [D512 TMA barriers and direct stores](projection_direct/transfer/pipeline/commit/README.md) passed 1/16 single-call forward, 16/16 eight-call forward and 32/32 backward groups. Running dW first was fastest on both cards. No runtime changes.

- [x] Record the [accepted single-call D512 O forward exception](#accepted-performance-exceptions). Keep the [7,168-warp packer](projection_direct/transfer/pipeline/turns/README.md), warp-local output and dW-first backward.
- [x] [D512 transfer on fresh seeds](masked_dense/joint_rotation/transfer/README.md) found that short SiTU rotations and a 12-update MXFP8 start each lowered loss in only two of six pairs. Keep standard NVFP4. Its 24 full-update timing groups passed 1.25×. All six common-readout comparisons still favored MXFP8 training.
- [x] Test the [D512 output projection input gradient on updates 13–160](masked_dense/joint_rotation/transfer/window/README.md). Final loss improved in six of six pairs. The short schedule passed 12/12 AdamW and 9/12 Muon speed groups.
- [x] [D512 mixed backward and fresh AdamW confirmation](masked_dense/joint_rotation/transfer/window/columns/README.md) verified exact replay for both optimizers and tested 99 schedules. New AdamW seeds improved on two of three pairs. The mixed Muon schedule remains below 1.25× during the intervention.
- [x] [Selective O gradients by block](masked_dense/joint_rotation/transfer/window/columns/blocks/README.md) screened 64 masks and verified static execution with 24 fresh 1,500-update runs. Both pairs passed every timing group. The mean loss improvement did not transfer to all seeds.
- **Recorded trade-off** · [Fixed-token loss](masked_penalty.md) is a reporting metric. Parity is outside the goal at user request. With both weight sets evaluated through MXFP8, 11 of 12 final Muon pairs and 8 of 12 AdamW pairs still favored MXFP8 training.

## Completed measurements and controls

- [x] [E128 router integration](masked_e128/depth8/restart/layer/README.md) reproduced both 331M checkpoint continuations through update 198 with local routing. This qualifies the routing change separately from the optimizer and expert publication harness.

- [x] [E128 with one price update and learned bias offset](bidi_phases/pools/conditioning/README.md#three-seed-precision-comparison) reached median 1.367× AdamW and 1.344× Muon over matched MXFP8 across three seeds at 3,000 steps. All 24 timing groups passed. Mean error rose by 0.088 and 0.250 pp respectively. The common MXFP8 evaluation on seeds 742 and 743 only partly closed the gaps. E32 retained its original schedule.

- [E32 SiTU derivative](masked_e32/stack/derivative/README.md) improved 524-step update time by only 0.06% with AdamW and 0.21% with Muon. Keep it experimental.
- [Dense gate stores and hidden scratch](masked_dense/refresh/situ_panels/README.md) cover 524 complete updates per arm at 8K, with optimizer recipes unchanged. Paired BF16 stores won 23 of 24 groups over the previous NVFP4 schedule. Both 32-trial searches chose paired stores. The optional two-panel path saved about 40 MiB at D1024. Full backward fusion regressed.

- [Replay E128 O and V derivatives](masked_e128/gradients/README.md) at 126 states across three seeds and two optimizers. All 9,000 training readings and six validation endpoints matched. Switching O dX removed 341 early Muon V spikes. Late update differences were largest in block 1. [Matched training](masked_e128/weight_gradients/README.md) with both O and V dW restored recovered 23% of the mean Muon loss gap. One seed regressed.
- [Measure D512 O graph boundaries and native pair conversion](projection_direct/transfer/pipeline/native/README.md). Eight calls reached 1.355–1.373× forward across four held-out medians. The fixed single-call schedule reached 1.218–1.264× forward and 1.408–1.544× backward. One unmarked graph for a projection and its backward reached 1.536–1.565× MXFP8.
- [Replay the two-choice QK and O input-gradient module](gradient_diagnosis.md#reproduce-the-selected-intervention). Across three seeds and both optimizers the experimental module reproduced all 9,000 E32 training readings and all 30 validation checkpoints.

- Fix QK RMSNorm in every layer for the remaining work. Exclude no-QK runs. Hold the optimizer recipes fixed.
- Run the E32 masked-byte comparison for three seeds per optimizer. The 1,500-update runs measured 1.122× AdamW and 1.085× Muon throughput at higher native loss.
- [Profile the original batch-wide bidirectional stack](masked_e32/profile/README.md) and check embedding and shared weight-gradient changes in complete updates.
- [Repeat with per-sample Sinkhorn and pooled QB and repair](masked_e32/per_sample/README.md). All six NVFP4 runs reached lower final loss than their batch-wide controls. NVFP4 reached 1.123× and 1.095× MXFP8 throughput with higher loss.
- [Verify bidirectional E32 inference](masked_e32/inference/README.md) with prepacked projections and experts, first-use tuning, restart and changing-input replay on both boards. Segmented 128-token repair gained 1.89–1.94× in the NVFP4 model with identical logits.
- [Isolate projection quality on E32](masked_e32/isolation/README.md). The projection switch raised native loss on six of six comparisons and SiTU on five of six. All 12 full MXFP8 controls matched every step and validation checkpoint. The bidirectional fixed-token quality gap remains open.
- [Separate O and QKV input and weight gradients](masked_e32/projections/README.md). Changing only O dX removes early V spikes. Two-choice NVFP4 dY recovered 50% of the AdamW and 12% of the Muon validation gap on the larger window at comparable speed. The training gap remains open.
- [Repeat projection dY selection on E128, D512 and D1024](projection_dy/README.md). Across four models the change lowered loss in 10 of 12 Muon pairs and raised loss in all three E128 AdamW pairs. Keep defaults unchanged.
- [Isolate V, QK and O dW on E32](masked_e32/v_weight/README.md) across 150 matched states and 30 new training runs. V alone almost halved the local Muon update error but increased mean loss. O had the largest average Muon benefit.
- [Separate dY from the partner operand in E32 projection backward](masked_e32/selective_dy/README.md). Across 54 trajectories, applying two-choice NVFP4 packing to QK and O dX recovered 23% of the Muon gap and 45% of the AdamW gap. Fixed-token parity remains open.
- [Test the X operand of V and O weight gradients in blocks 1–2](masked_e32/activation_dw/README.md). The 54 trajectories include a decoded control and evaluation on 315,392 new targets. Preserving O inputs improved two Muon seeds and regressed three AdamW seeds. Keep dW unchanged.
- [Check selective QK and O dX packing on both dense encoders](selective_dx/README.md). D1024 AdamW improved on all three fresh seeds at 1.433× MXFP8. The small D512 changes varied by seed. [Gradient diagnosis](gradient_diagnosis.md) separates early V spikes from later Muon sensitivity.
- [Trained dense bidirectional inference](masked_dense/README.md#inference-with-identical-learned-weights) reached 1.355–1.448× packed MXFP8 at D512 and 1.645–1.825× at D1024 from 128 to 8,192 tokens, including changing-input graph checks and fresh-process reuse.
- [Trained E128 inference](masked_e128/inference/README.md) on both 5090s passed restart and changing-input checks at 128 through 32,768 tokens. At 32K, NVFP4 reached 1.144–1.162× packed MXFP8 with a loss increase of 0.00170–0.00404 on the same weights.
- [Isolate four prenorm choices and a zero-logit sink](masked_e32/stabilization/README.md) in bidirectional attention. Keep QK RMSNorm and both optimizer recipes fixed. The five-way comparison covers one seed.
- Extend matched bidirectional learning and memory comparisons across [two dense encoders](masked_dense/README.md), E32 and E128 with seeds 741–743, AdamW and Muon plus AdamW. Across 24 dense runs D1024 AdamW reached 1.397×, D512 AdamW 1.269×, D1024 Muon 1.227× and D512 Muon 1.166×.
- [Dense update comparison](masked_dense/refresh/README.md) measured 18.8% faster NVFP4 steps at D512 and 4.4% at D1024 from batching Muon. Both precisions matched their original histories for 524 updates. With the same optimizer improvement, NVFP4 reached 1.193× MXFP8 at D512 and 1.239× at D1024. Retuning raised D1024 to 1.244×.
- [Dense SiTU cache hints](masked_dense/refresh/evict/README.md) improved full training throughput by 0.69–0.86% across three seed-741 comparisons with identical 524-step histories. Both widths selected the hint in 32-trial searches.
- [Generating scale samples inside backward](masked_dense/refresh/rounding/README.md) preserved all 524 steps of seed 741. D512 AdamW reached 1.29983× and 1.30028× in two comparisons with four of eight groups at or above 1.30×. D512 and D1024 Muon reached 1.216× and 1.268×. On E32 the combined change lost the first group for both optimizers.
- [Compare early and late precision switches](masked_dense/precision_tail/README.md) at D512. The first 12 MXFP8 updates reduced the Muon gap by 33% on the larger window with common evaluation. Only one seed improved on the original window.
- [Separate the forward value and local backward precision](masked_dense/directions/README.md). MXFP8 backward with NVFP4 forward recovered 85% of the native Muon loss gap on the additional window. The diagnostic recomputes local SiTU state and has no throughput qualification.
- [Trace D512 gradients and optimizer updates](masked_dense/directions/gradients/trace/README.md) across three seeds. The largest individual improvement in the [weight-gradient comparison](masked_dense/directions/gradients/roles/README.md) came from SiTU. MXFP8 input gradients reduced loss on all six optimizer and seed pairs.
- [Separate down dW error sources](masked_dense/directions/gradients/down/README.md) on D512 across all three seeds and both optimizers. Reconstructing SiTU improved native loss on five of six pairs and reached 1.751–1.756× forward and 1.357–1.370× backward in isolated comparisons. Across 524 matched updates on seed 741, it reached 1.254× AdamW and 1.185× Muon, losing 1.33% and 0.84% against the NVFP4 control.
- [Separate cancellation from token imbalance](masked_dense/directions/gradients/balance/README.md) for SiTU down dW. Balancing reduced local error in all 144 learned observations. The six-block variant improved native loss on four of six training pairs and missed the backward performance target. Keep the default unchanged.
- [Identify dX propagation and local SiTU error sources](masked_dense/directions/gradients/paths/README.md) with eight matched dX combinations, 30 independent mixed-gradient training runs and six BF16 derivative-point tests. The derivative-point probe helped five of six native validation pairs with all gradient GEMMs still NVFP4. These diagnostic graphs do extra work.
- [Test gate/up scale selection](masked_dense/directions/gradients/grid/README.md) across 36 D512 training runs. Six scales improved local Jacobian error in 144 of 144 learned observations, with lower loss in four of six pairs on the larger window. The full update lost 0.41–0.50% versus native NVFP4.
- [Test first versus last SiTU blocks and random-stream sensitivity](masked_dense/directions/gradients/depth/README.md). Across 36 new runs, six scales in the last two blocks helped all three Muon seeds on the larger window but hurt AdamW. At fixed states, about 41% of squared late Muon update disagreement varied with the CUDA random stream.
- [Separate SiTU Hadamard signs and stochastic scale rounding](masked_dense/directions/gradients/streams/README.md) in 2,688 matched single updates. Across 30 new training runs, nearest SiTU scale rounding improved larger-window loss in five of six pairs. Freezing all signs improved only one pair.
- [Repeat nearest SiTU scale rounding at D1024](masked_dense/rounding_width/README.md). All 12 controls reproduced 1,500 updates. Nearest lowered larger-window loss in four of six pairs and improved throughput by 0.18–0.25% versus stochastic NVFP4. The resulting 1.437× AdamW and 1.258× Muon speeds use the original convergence schedules with batched Muon, cache hints and inline rounding.
- [Locate early V spikes and measure the O input gradient intervention](masked_dense/directions/gradients/angle/README.md). On D512, changing only O dX to MXFP8 removed 274 Muon and 217 AdamW spikes on matched states through step 64. Using it for those first 64 updates recovered 15.9% of the final Muon loss gap on three seeds. AdamW was flat. The two-choice NVFP4 gradient packer improved late Muon update agreement in 33 of 33 comparisons but left mean loss essentially unchanged.
- [Trace each Muon iteration and isolate SiTU singular directions](masked_dense/directions/gradients/spectrum/README.md). Replayed both solver precisions across three seeds and verified the BF16 outputs exactly.
- [Isolate O backward operands and token error accumulation](masked_dense/directions/gradients/output/README.md). Restoring only dY eliminated all measured early V spikes. A per-sequence mean correction throughout training improved mean native loss by 0.00207 for Muon and 0.00308 for AdamW, with a 1.50–2.17% throughput cost. The early-only variant regressed every Muon seed.
- [Vary the SiTU dW token rotation at fixed scale-group size](masked_dense/directions/gradients/tokens/README.md). All 36 D512 runs completed. Every NVFP4 variant beat MXFP8 loss at the estimated equal-time budget. Mean native loss remained higher at equal tokens.
- [Combine SiTU rotation length and gradient scale rounding at D512 and D1024](masked_dense/joint_rotation/README.md). The lowest native losses recovered 75% and 50% of the AdamW gap and 18% and 17% of the Muon gap. These selections used the same three seeds. AdamW reached 1.303× and 1.437×, Muon 1.216× and 1.256×.
- [Separate SiTU channel rotations for down and gate/up input gradients](masked_dense/directions/gradients/channels/README.md). Across 48 trajectories and 150 sampled states, changing channels alone barely affected complete-update speed or the persistent Muon discrepancy. Keep the standard channel transform.
- [Isolate SiTU weight gradients by block and scale rounding by derivative](masked_dense/directions/gradients/local_dw/README.md). The first two blocks recovered 4% of the Muon loss gap with MXFP8 dW. Nearest NVFP4 dW scale rounding there recovered 72% with AdamW and raised mean Muon loss.
- [Separate E32 derivative effects](masked_e32/gradients/README.md) on 150 fixed states and three seeds per optimizer. O input gradients removed the early V spikes. Restoring routed dW alone raised validation loss on six of six comparisons. Restoring all backward paths improved all six.
- [Test sequence mean correction on E32](masked_e32/out_mean/README.md) across 30 trajectories and 150 matched states. Adding it to two-choice dX packing removed all remaining early Muon V spikes but worsened loss by 0.00443 on average and cost 1.28% throughput. Keep the correction off.
- [Bidirectional E128 at 32K](masked_e128/README.md) reached 1.346× AdamW and 1.325× Muon plus AdamW with optimizer-prepared routed weights. All 24 paired groups passed 1.30×. All six pairs favored NVFP4 at matched time. Muon still trailed at equal updates.
- [Isolate weight publication on E128](masked_e128/packing/README.md). The forward-packed alternative reached 1.318× AdamW and 1.314× Muon. Grouped publication improved throughput by 2.1% and 0.4% respectively. The Muon difference was inconclusive.
- [Extend the registered E32 backward and grouped Muon](masked_e32/stack/README.md). Exact replay covers 4K, 8K, 16K and 32K expert gradients. At 8K, AdamW and Muon preserved every step of their original histories through step 524.
- [Compare split-K shared expert gradients](situ_sparsity/split_dw/README.md) on both 5090s. D768 H512 cleared backward from 8K through 32K. D512 H512 still falls short. Full E32 at 32K reached 1.198× AdamW and 1.172× Muon on seed 741.
- [Fuse early repair proposals](masked_e32/stack/repair/README.md) for E32. Both formats reproduced seed 741 through 524 updates. Fused repair improved 15 of 16 paired groups.
- [Combine inverse rotary, QK RMSNorm backward and QKV gradient packing](masked_e32/stack/rotary/README.md). All three schedules preserved seed 741 through 524 updates on both optimizers. One tile won eight of eight groups by 0.23–0.33% over separate NVFP4 preparation.

## Accepted performance exceptions

These exceptions cover isolated training throughput only. Of 30 measured shapes, 24 passed both phases with [fresh packing](coverage.csv) and [three more passed with optimizer-prepared weights](pair_peak/README.md). The three remaining shapes below missed at least one phase. Correctness, inference and whole-update thresholds are unchanged.

- Dense D768 H256 at 2,048 tokens reached 0.84–0.85× forward and about 1.06× backward. The workload is too narrow to justify further tuning at present.
- Routed E32 D512 H128 top-four at 4,096 tokens reached 1.434–1.449× forward and 1.160–1.182× backward with prepared weights. Another 9–10 µs would be needed in backward.
- D512 O forward at 4,096 tokens reached 1.313× and 1.321× in the [fixed dW-first comparisons](projection_direct/transfer/pipeline/commit/fixed.csv). The exception applies only to one call. Across eight independent calls, all 16 [selected forward groups](projection_direct/transfer/pipeline/commit/paired.csv) reached 1.35×. All 32 selected backward groups cleared 1.20× across both depths.

## Existing component measurements and historical model studies

**Earlier decoder scope.** The E32 and E128 throughput and training studies use causal attention with batch-wide balanced routing. Future bytes can change earlier predictions. Treat these as throughput and matched precision studies for that routing policy. They do not establish autoregressive quality or incremental decoding parity. [Prefix checks and updated E32 router timings](quant_prep/e32_decoder/stack/profile/README.md)

**24 of 30 fresh-packing shapes passed both phases.** At 8K tokens or more, 16 of 18 passed. Both remaining 8K workloads have separately measured passes with optimizer-prepared weights. Those paths require a different weight producer and scale policy. They do not change the [fresh scorecard](coverage.csv).

## 1. Dense and routed SiTU

- [x] Dense SiTU reached 1.35× full MXFP8 in both directions on all seven shapes at 4K or above.
- [x] Document the narrow dense 2K D768 H256 exception. Both phases missed.
- [x] Six of ten fresh routed shapes passed both directions, including all routed shapes above 8K. The tests include combine and route gradients with supplied assignments.
- [x] [Optimizer-prepared training](pair_peak/README.md) passed both directions on E32 8K, E64 4K and E128 8K. [Repeat measurements](pair_peak/recheck/README.md) confirmed the latter two. This path uses directional 1×16 packing and delayed factors.
- [x] Record where preparation matters. Fresh 16×16 packing misses on E32 4K and 8K, E64 4K and E128 8K. At E32 4K even prepared backward needs [about 9–10 µs](quant_prep/e32_profile/README.md). [Current-weight summaries](quant_prep/published/README.md) are another distinct option.
- [x] [Registered E32 backward](quant_prep/e32_decoder/registered/README.md) now works through a local opt-in Inductor pass with no GEMM compiler patches. The six-block GPU 0 run preserved RNG, optimizer state, validation and every step in the history through 524 updates at both 4K and 8K.
- [x] GPU 1 repeated both isolated shapes and the 524-update AdamW 8K decoder with identical history. The isolated branch still misses 1.35× forward. Only 8K clears backward.

## 2. Attention projections

- [x] [Separate phase tuning](projection_direct/transfer/retention/README.md) uses joint timing for saved-state decisions and verifies backward savings against the same gradient kernels. Both cards chose packed columns at D768 O 8K and BF16 saves at D512 O and QKV 4K.
- [x] All 12 projection shapes cleared 1.20× backward, and 11 cleared 1.35× forward. All QKV and GQA shapes passed both. The learning comparisons keep the attention core in BF16.
- [x] [D512 O at 4K](projection_direct/transfer/pipeline/README.md) is an accepted single-call forward exception. Backward and the eight-call forward comparison passed.
- [x] [Test alternate work distribution and submission](projection_direct/transfer/pipeline/split_fit/README.md). All 50 new schedules passed numerical checks per GPU. Keep the incumbent at 1.290–1.322× forward for one call and 1.377–1.395× across eight.
- [x] Trained with NVFP4 QKV and O. [3,000-step comparisons](projection_direct/duration/README.md) support retaining stochastic rounding. Fixed-token loss still trails MXFP8.

## 3. Inference

- [x] [Experimental snapshots](../inference.md#experimental-inference-snapshots) support prepacking, aggressive first-use tuning, [cache reload and graph replay](inference_reuse.md).
- [x] [Small H128 inference](quant_prep/inline_gate/tuning/README.md) covered 188 legal schedules and [trained E128 prefill](quant_prep/inline_gate/prefill/README.md) reached 1.089–1.133× packed MXFP8 with unchanged logits versus the earlier NVFP4 path.
- [x] [Integrated prefill](trained_inference/integrated/README.md) checked trained dense and E128 checkpoints through 8K tokens, including setup, reload, warm latency, memory and held-out quality. The inline and shared-pack options remain opt-in.

## 4. Stabilization

- [x] [126 endpoints](stabilization/README.md) covered RMSNorm, TanhNorm, DyT, Derf, QK normalization and sinks. No intervention consistently narrowed the NVFP4 penalty across optimizers. Retain prenorm RMSNorm, QK norm and no sink as the control.

## 5. Matched learning and full updates

- [x] [90 runs](matrix/README.md) covered two dense and three routed models, BF16/MXFP8/NVFP4, AdamW and Muon with AdamW, and three seeds at 600 steps. [Longer comparisons](factorial/README.md) covered selected models at 3,000 steps.
- [x] [E128 32K holdout](directional/writeback/holdout/README.md) reached 1.379× AdamW and 1.344× Muon full training throughput. Native NVFP4 won all 30 late equal-time comparisons on the primary split. At equal data, AdamW met both quality limits on both splits. Muon missed both on both splits.
- [x] [Combined E32 decoder](quant_prep/e32_decoder/stack/README.md) ran 524 updates at 4K and 8K with AdamW and Muon. The AdamW schedule change preserved all steps and validation exactly. Full MXFP8 comparisons measure fixed steps. Muon loss remains higher.
- [x] [Eight-block E128 at 331M parameters](masked_e128/depth8/README.md) reached 1.372× AdamW and 1.353× Muon plus AdamW. All 24 timing groups passed. Loss and error improved at equal training time on all six seed pairs. Mean Muon error rose 0.243 percentage points at equal data. The shared H512 SiTU backward remains near parity with MXFP8 in isolation.
- [x] [Fresh-process resume with all 16 writers](masked_e128/depth8/restart/README.md) matched both optimizer runs through update 198. Separate live tuner integration checks covered D512 QKV and O at 4K and D768 O at 8K in eager, compiled and captured execution with activation checkpointing.
- [x] [Tuned D512 integration](masked_dense/stack/README.md) reproduced 1,500 updates per precision and optimizer on seed 741. Full training reached 1.361× AdamW and 1.254× Muon. Fresh processes resumed through update 1,508 exactly. Packed inference matched live logits in eager, compiled and captured runs. All 18 training schedules reloaded without new trials.
- [x] [D1024 save policies](masked_dense/stack1024/README.md#which-forward-work-pays-for-itself) matched all 524 updates per arm. Preparing both projections beat QKV alone by 0.71% on GPU 0 and 0.18% on GPU 1. Explicit refinement recovered the missed O choice in 5/16 searches. Keep the matched backward checks.
- [x] [D1024 integration](masked_dense/stack1024/README.md) repeated the same checks on eight blocks with 24 tuned modules, including both save policies. Full training reached 1.474× AdamW and 1.279× Muon on seed 741. Both checkpoint continuations and all historical readings matched.
- [x] [Packed inference after Muon](masked_dense/muon_prefill/README.md) reached 1.307–1.391× packed MXFP8 on D512 and 1.606–1.792× on D1024. Loss increased on the same weights at every measured shape. Both original AdamW weight hashes matched the archived evaluations.
- [x] [Tuned E128 integration](masked_e128/depth8/tuned/README.md) reproduced the paired updates and overlapping continuations on all three seeds. All 24 timing groups passed.
- [x] [Three-seed tuned stack qualification](tuned_encoders/README.md) covered D512, D1024 and E128 with AdamW and Muon plus AdamW. All 72 groups cleared 1.25× on wall and GPU clocks. All 18 pairs had lower NVFP4 loss and error at equal time. [Interactive scorecard](tuned_encoders/index.html)
- [x] [Fresh-process deployment](tuned_encoders/deployment/README.md) measured one-time search, 12 startups with 1,500 updates and six first-update profiles. All eight additional D512 compiler-cache trajectories matched. At 1,500 updates with cached schedules, E128 and D1024 repaid startup. D512 did not. The optional E128 grouped fallback avoided 106–114 seconds and matched both measured writer choices.
- [x] [D512 executable reuse](tuned_encoders/deployment/objects/README.md) preserved all 16 full histories. At 1,500 updates with startup the two speedups improved from 0.879× to 1.181× and 1.146×. Both training loops still pass 1.25×.
- [x] [Eight-block E128 inference](masked_e128/depth8/inference/README.md) reached 1.092–1.204× packed MXFP8 and 1.193–1.622× BF16 at 512–32,768 tokens. Both NVFP4-trained checkpoints matched the archived endpoint on both evaluation splits. On the same learned weights, packed NVFP4 increased loss in all eight comparisons.
- **Recorded trade-off** · At fixed token count, NVFP4 loss was higher in 15/18 pairs, including all nine Muon comparisons. Keep the measured stacks opt-in.

[All timing groups](scorecard.csv) · [Interpretation and workload table](overview.md) · [Priorities](priorities.md)
