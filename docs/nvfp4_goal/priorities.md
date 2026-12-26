# NVFP4 priorities for training and inference

**Qualification complete for bidirectional encoders.** See the [final checklist](checklist.md) for measured passes, accepted exceptions, startup cost and fixed-token loss.

## Experiment history

[D512 TMA barriers, stores and backward order](projection_direct/transfer/pipeline/commit/README.md) found all 16 explicit TMA byte-count variants compiled to the same instructions as their implicit counterparts. A direct store with permuted W reads lost on both cards. Keep dW first.

[D512 activation and weight packing](projection_direct/transfer/pipeline/xfirst/README.md) tested 29 fresh schedules and 12 activation schedules per format on both GPUs. Prepacked weights gave 1.290–1.332× single-call forward after tuning, with slower NVFP4 across eight calls. Keep joint packing. Changing weight supply alone does not close the 4K gap.

[D512 launch settings](projection_direct/transfer/pipeline/launch/README.md) verified all 36 launch configurations on each GPU. Early signaling gained 4.67–4.77% over serial launch in the eight-call screens and is already enabled. Removing the unit cluster won 2/16 direct eight-call groups. Preserve current launch settings. Further single-call work needs to cut the first pack-to-product interval or the graph replay cost.

[D512 reciprocal and lane mapping](projection_direct/transfer/pipeline/reciprocal/README.md) tested 36 schedules on both boards. All 238 scale combinations matched the refined reciprocal. The initial 2.9% direct gain on GPU 0 fell to 0.18% on repeat and reversed on GPU 1. Keep the registered path. Fixed-token parity is outside the goal.

[D512 O store and selection checks](projection_direct/transfer/pipeline/burst/README.md) found a median 3.3% apparent gain across 14 single-call searches against the current kernel. The same choices lost 1.5% at the median on independent pairs. Requiring a competitive eight-call result also failed fresh confirmation on both cards. Keep the registered schedule and stop expanding output store variants.

[Tuned encoders](tuned_encoders/README.md) passed all 72 complete-update comparisons across three models, two optimizers and three seeds. D512 with Muon had the smallest margin at 1.25162× in its slowest group. All 18 validation pairs favored NVFP4 on loss and error at equal time. Equal-data loss rose in 15 pairs. Preserve the opt-in boundary. The [deployment measurements](tuned_encoders/deployment/README.md) show that FX graph reuse alone leaves D512 slower at 1,500 updates. The [CuTe profile and executable reuse checks](tuned_encoders/deployment/objects/README.md) reduced NVFP4 startup to 4.11–4.13 s and brought both formats down to three benchmark-local builds. Use this opt-in path for repeated D512 jobs. Further startup work should target framework tracing and model construction. Keep the fixed RMS prenorm and QK norm control. Leave the stabilization sweep closed.

[Selective O gradients by block](masked_dense/joint_rotation/transfer/window/columns/blocks/README.md) passed 24/24 whole-update groups with MXFP8 O dX only on updates 13–160. AdamW blocks 2 + 5 recovered 52% of the mean fixed-token loss gap and Muon blocks 3 + 6 recovered 36%. Each regressed on one of three fresh seeds. Keep the standard path. Further performance work should return to the remaining D512 4K single-call forward case.

[D512 mixed backward and fresh AdamW confirmation](masked_dense/joint_rotation/transfer/window/columns/README.md) reduced isolated O projection backward from 40.91 to 30.24 µs. Three new AdamW seeds passed all speed groups and recovered 44% of the mean loss gap, with one regression. Keep standard NVFP4. The best retuned mixed Muon replay passed only 3/12 groups while active.

[D512 output projection input gradient on updates 13–160](masked_dense/joint_rotation/transfer/window/README.md) reduced final loss on all six exploratory pairs and recovered 77% of the AdamW gap and 19% of the Muon gap. Before the packing change, Muon missed 1.25× in all three groups where the intervention ran. Keep the defaults unchanged.

[D512 transfer on fresh seeds](masked_dense/joint_rotation/transfer/README.md) found that short SiTU rotations and a 12-update MXFP8 start each lowered loss in only two of six pairs. Keep standard NVFP4. Its 24 full-update timing groups passed 1.25×. All six common-readout comparisons still favored MXFP8 training.

[331M E128 inference](masked_e128/depth8/inference/README.md) reached 1.092–1.204× packed MXFP8. Sharing router code saved 12.29–12.96 seconds across four first calls per format. The largest remaining cold cost on the MXFP8 side was projection tuning. Compare steady inference and first use separately. The same-weight loss increase was larger on the Muon checkpoint.

**Current scope** · Defer E32 experiments. The [eight-block E128](masked_e128/depth8/README.md) passed the matched-time comparison on all six seed pairs. All 96 [active timing groups](bidi_active.csv) cleared 1.25×. The [331M checkpoint and projection checks](masked_e128/depth8/restart/README.md) passed. Continue to report equal-data loss and error alongside matched-time results. Fixed-token parity is outside the goal.

[D512 O packing code reuse](projection_direct/transfer/pipeline/fold/README.md) tested 46 alternatives per GPU. Only 1 of 16 selected single-call forward groups met 1.35×. All 16 eight-call forward and all 32 backward groups passed. Keep the registered packer.

[D512 O work distribution and graph submission](projection_direct/transfer/pipeline/split_fit/README.md) tested 50 further schedules per GPU. Smaller tiles, concurrent 4/6 fits and K256 with warp stores missed the single-call forward goal in 24/24 held-out groups. Pre-queuing the whole batch also missed. Keep the current K128 schedule. Prioritize broader end-to-end qualification over more local schedule changes.

[D512 O graph boundaries and warp layouts](projection_direct/transfer/pipeline/panels/README.md) measured 1.323× forward at one call and 1.390× across eight on both GPUs. Neither new warp layout won its held-out single-call comparison. Unmarked joint replay reached 1.535–1.610× F+B. Keep the registered schedule and the separate forward gate.

[Tuned D1024 modules](masked_dense/stack1024/README.md) reached 1.474× AdamW and 1.279× Muon and reproduced all seed 741 readings at each precision. Both fresh-process checkpoint continuations and packed inference checks passed. [Muon checkpoint prefill](masked_dense/muon_prefill/README.md) improved speed at both widths with a small positive loss gap. Keep these separate from the three-seed scorecard.

[E128 learned routing](bidi_phases/pools/conditioning/README.md#router-change-at-fixed-nvfp4-precision) gained 0.72% with AdamW and 0.75% with Muon at fixed NVFP4 across three seeds. All six 3,000-step comparisons improved validation error. Keep E32 global with five price updates. The smaller solve loses the savings to extra repair work in four-pool replay.

The earlier scorecard including E32 met the **1.25× complete-update target** for [six of eight bidirectional combinations](bidi_targets.csv) across three seeds. [E32 residual fusion](masked_e32/stack/residual/README.md) improved both formats over [BF16 gradient reuse](masked_e32/stack/gradient_reuse/README.md). At 8K the matched residual-only runs reached 1.1999× AdamW and 1.1572× Muon on seed 741. [Restoring fused QKV rotary backward](masked_e32/stack/axes/README.md) reached 1.2024× and 1.1615× respectively, leaving 0.31 and 0.70 ms. Zero-aware packing alone lost seven of eight training groups. [Backward attribution](masked_e32/stack/gradient_reuse/README.md#backward-preparation) puts projection gradient preparation at 249–256 µs and SiTU derivatives at 209–216 µs. [Four phase profiles](bidi_phases/README.md) put E32 routing at 37.2% of NVFP4 forward and BF16 attention at 23.3% of backward. The [fixed-pool comparison](bidi_phases/pools/README.md) supports an E128 throughput option. Retain global E32 routing with shared-expert overlap. Further E32 experiments are deferred. Preserve optimizer recipes and training histories. Component targets are unchanged.

[E32 SiTU derivative](masked_e32/stack/derivative/README.md) improved 524-step update time by only 0.06% with AdamW and 0.21% with Muon. Keep it experimental.

[D512 split-K](masked_dense/refresh/splits/README.md) helped SiTU down dW in eight of eight groups. Projection splits lost their isolated advantage in complete updates. Keep both opt-in.

[D512 O warp-local stores](projection_direct/transfer/pipeline/warp_out/README.md) improved forward by 1.5–1.6% against the cooperative NVFP4 pipeline at eight calls per graph. Both 5090s chose the new schedule on trial four. The registered path cleared 1.35× MXFP8 in all eight groups at that depth and missed all eight single-call groups. The gap before graph replay absorbed the 256 ns reduction in GPU kernel span.

[D512 O at 4K with native conversion and a graph boundary check](projection_direct/transfer/pipeline/native/README.md) passed the eight-call forward median in four of four measurements on two boards and missed all 16 single-call groups. The NVFP4 pack-to-end span was 5.41–5.63 µs but the median start-to-start period was 8.192 µs on both boards. Retain the simpler packer. Only count savings from joint capture where separate graph launches actually exist.

[E32 sequence correction](masked_e32/out_mean/README.md) removed every early Muon V spike when combined with two-choice QK and O dX packing. Adding the correction improved all 33 late V Nesterov inputs but only 9 actual V updates. It raised loss on every Muon seed and reduced training speed under both optimizers. Keep the simpler two-choice candidate. Require held-out learning and whole-update throughput evidence before accepting another correction.

[D512 O at 4K with live backward traffic](projection_direct/transfer/pipeline/slots/README.md) reached 1.355–1.357× MXFP8 forward across eight distinct calls. The incumbent also passed the eight-call median in that session. One call remains below target. Keep compact as a control and qualify close winners with the actual replay cadence. The independent stores raised shared memory by 16 KiB without a reliable speed advantage.

[Dense transfer on fresh seeds](selective_dx/README.md) found a clear benefit from selective QK and O dX packing on D1024 AdamW. It improved three of three runs against standard NVFP4 at 1.433× MXFP8 throughput. D512 remains sensitive to seed. Keep the policy experimental. The [gradient diagnosis](gradient_diagnosis.md) separates early V spikes, directional changes in Muon and actual validation effects.

[E32 projection inputs in the first two blocks](masked_e32/activation_dw/README.md) improved mean Muon loss by 0.00376 with the O input preserved. AdamW lost all three pairs. Preserving V as well reduced the Muon benefit and cost AdamW 0.00894. Leave dW unchanged. The two-choice QK and O dX policy won five of six pairs on a new validation window.

[Selective NVFP4 projection gradient packing](masked_e32/selective_dy/README.md) lowered E32 loss for all six optimizer and seed pairs when applied to QK and O dX. The same change for dW alone raised loss in all six pairs. QKV shares an outer factor, so changing QK packing can also affect decoded V.

[Separating V from QK and O weight gradients](masked_e32/v_weight/README.md) points to O and its interaction with QK for Muon. Switching all projection dW to MXFP8 recovered 43% of the larger-window loss gap. QK and O together recovered 38%. Every dW-only combination raised mean AdamW loss. Keep the current optimizer recipes. Check any change to O packing together with the activation derivative and measure actual validation on both optimizers.

[Two-choice projection dY across four encoders](projection_dy/README.md) recovered 11–20% of the mean Muon loss gap at essentially unchanged speed. E128 AdamW regressed on all three seeds. Keep current defaults. The [E32 derivative probes](masked_e32/projections/README.md) point to late weight-gradient direction as a larger remaining issue than early V spikes.

[E32 matched gradients and validation](masked_e32/gradients/README.md) show why ranking precision changes by single-step update agreement is risky. Routed dW alone lowered the late hidden update difference from 36.71% to 18.63% for Muon and from 11.48% to 5.10% for AdamW. It raised held-out loss in all six runs. Restoring the entire backward path lowered loss in all six. Keep the current optimizer settings and require validation on actual trajectories.

[SiTU weight gradients by depth](masked_dense/directions/gradients/local_dw/README.md) recovered 4% of the Muon loss gap with MXFP8 dW in the first two blocks, 27% in the middle two and 23% in the last two. Nearest NVFP4 dW scale rounding in the first two improved all three AdamW seeds but raised mean Muon loss. Keep the defaults. Check loss on several independent runs before using a reduction in update discrepancy to select a precision policy.

[Compact D512 O packing at 4K](projection_direct/transfer/pipeline/compact/README.md) saved 128 ns of median packing time on each card in the single-call trace. Independent replays reached 1.248–1.280× MXFP8 forward with one call and 1.342–1.346× with eight distinct calls. No forward group passed 1.35×. Keep the current dispatch.

[SiTU dX channel rotations](masked_dense/directions/gradients/channels/README.md) barely changed the full Muon update. Signs-only dX reduced late O gradient discrepancy from 19.53% to 19.12%, while the hidden update difference moved from 37.43% to 37.51%. Four-channel mixing improved mean Muon loss by 0.00204 with substantial seed variation. Keep the channel axis fixed. Test changes that reduce error in both SiTU derivatives together.

[SiTU backward at two widths](masked_dense/joint_rotation/README.md) found that the first two blocks’ SiTU weights account for 42.7% and 34.3% of late squared Muon update disagreement. Shorter token mixing with nearest rounding improved all six AdamW pairs using width-specific choices. The lowest mean Muon losses recovered 17–18% of the fixed-token gap. The two changes worked against each other at D1024 under Muon. Keep the current defaults and optimizer recipes. [Compare layers and projections](masked_dense/joint_rotation/index.html).

[SiTU dW rotation length](masked_dense/directions/gradients/tokens/README.md) reduced late Muon SiTU update disagreement from 39.65% to 37.93% with paired signs alone. The best native loss improvements were 0.00423 for AdamW with signs alone and 0.00228 for Muon with four-token transforms. Full update speeds stayed within 0.3% of the 16-token path. The combined study above extends this test to D1024.

[Muon iteration and direction replay](masked_dense/directions/gradients/spectrum/README.md) measured 35.86% late solver disagreement in BF16 and 35.71% in FP32. Keeping only the smaller 384 SiTU directions reproduced 96.9% of the solver discrepancy. Evaluate SiTU dW candidates through the optimizer as well as on raw gradients.

[O operand isolation](masked_dense/directions/gradients/output/README.md) traced early V norm spikes to the incoming dY. Preserving the per-sequence O input-gradient mean removed 274 of 274 Muon spikes, yet applying this correction for only 64 steps regressed all three Muon seeds. The full-run version improved two seeds per optimizer at a throughput cost of 1.50–2.17%. Keep the default. Restoring both O operands reduced late Muon update disagreement by just 0.22 percentage points. Prioritize persistent SiTU derivative errors over further O stabilization.

[Early V spikes on D512](masked_dense/directions/gradients/angle/README.md) disappeared on matched states when only O dX changed to MXFP8. The first 64 updates with that switch improved final Muon loss on three seeds and recovered 15.9% of the gap. The two-choice NVFP4 packer reduced late Muon update discrepancy only from 37.43% to 36.75% despite improving all 33 matched comparisons. For the persistent discrepancy, prioritize SiTU. Keep the optimizer and public defaults fixed.

[Matched D1024 replay](masked_dense/rounding_width/README.md) showed early V-head norm spikes at steps 8–48 and a sustained change in update direction. SiTU accounted for 76.9% of squared late Muon update disagreement. Nearest scale rounding improved mean loss on both optimizers but reduced Muon update disagreement by only 0.48%. Prioritize changes to SiTU backward operands that can reduce directional error at the current throughput. Keep Muon fixed.

[Independent backward random streams](masked_dense/directions/gradients/streams/README.md) assign 81.5% of random Muon update variation to SiTU Hadamard signs, or 33.6% of total squared disagreement with MXFP8 backward. Freezing all signs hurt mean loss with both optimizers. Keep fresh signs. Nearest rounding of SiTU gradient scales improved five of six D512 pairs on the larger validation window. The [D1024 replication](masked_dense/rounding_width/README.md) improved four of six pairs. Keep the defaults unchanged.

[SiTU depth and repeated draws](masked_dense/directions/gradients/depth/README.md) put the largest reduction in immediate Muon update disagreement in blocks 1–2 and the bigger improvement in propagated V and O gradients in blocks 5–6. Six scales in the last two blocks improved three Muon seeds and regressed three AdamW seeds on the larger window. Keep the default. Separate signed rotation from rounding in the next test of the random component. Together they explain about half of squared SiTU update disagreement and a smaller fraction for V and O at fixed states.

[Six gate/up scale candidates](masked_dense/directions/gradients/grid/README.md) reduced local SiTU Jacobian error in all 144 learned states. Changing just the saved derivative point helped one of three seeds per optimizer. The six-scale path recovered 13% of the D512 Muon loss gap on the larger window and cost 0.50% of update throughput. Keep 4/6 as the default. Further tests should distinguish changes to the returned value from changes to saved operands.

[Matched dX paths and SiTU derivative points](masked_dense/directions/gradients/paths/README.md) put 72.4% of Muon's propagated raw gradient discrepancy in SiTU dX. Changing that path together with gate/up dW helped all three Muon seeds. Recomputing only the derivative point in BF16 while retaining NVFP4 backward GEMMs helped five of six optimizer and seed pairs. Investigate cheaper NVFP4 gate/up preactivation accuracy before further isolated gradient packing changes. Keep the diagnostic recomputation out of production.

[Token balancing before the down dW rotation](masked_dense/directions/gradients/balance/README.md) reduced the Muon down update difference from 39.56% to 31.77% at matched states. Across all hidden updates the change was smaller, from 37.43% to 35.89%. All-block balancing improved mean loss for both optimizers, with two of three seeds improving for each. Keep this experimental. Backward reached 1.314–1.329× MXFP8.

[Down dW reconstruction](masked_dense/directions/gradients/down/README.md) reduced native loss in five of six D512 training pairs. It reached 1.357–1.370× isolated MXFP8 backward, while adding 3.5–4.0% versus current NVFP4. It cost 0.84–1.33% of full training throughput. Keep the existing default. The largest local differences remain in the first two blocks. Token summation generally reduced relative error on the measured states.

[D512 gradient traces](masked_dense/directions/gradients/trace/README.md) show that Muon amplified directional differences, particularly in the first two blocks. [Isolated weight gradients](masked_dense/directions/gradients/roles/README.md) favor investigating SiTU first. Keep the optimizer fixed. The [input-gradient comparison](masked_dense/directions/gradients/README.md) benefited both optimizers.

[D512 precision switches](masked_dense/precision_tail/README.md) recovered a third of the Muon training gap on the larger validation window with 12 initial MXFP8 updates. The effect varied across seeds and windows. Keep the recipes fixed until the forward and backward contributions are clearer.

[Direct register loads at D512 O, 4K](projection_direct/transfer/pipeline/registers/README.md) matched the TMA kernel span on GPU 0 but lost both eight-call comparisons on each board. The existing two-stage TMA schedule reached 1.328–1.344× MXFP8 forward with eight distinct calls and 1.261–1.300× with one. All groups still missed 1.35× forward.

[Fused E32 repair proposals](masked_e32/stack/repair/README.md) improved complete updates by 0.98–1.48% with exact replay for 524 updates. Both precision arms gained, leaving the NVFP4 ratio at 1.155× with AdamW and 1.113× with Muon. [Fusing NVFP4 QKV gradient preparation](masked_e32/stack/rotary/README.md) reached 1.159× and 1.118×. The entire remaining QKV backward span is under 0.50 ms, compared with the 0.93–1.47 ms needed for 1.30×.

[Generating scale samples inside backward](masked_dense/refresh/rounding/README.md) preserved all 524 steps of seed 741. D512 AdamW reached 1.29983× and 1.30028× in two comparisons with four of eight groups at or above 1.30×. D512 and D1024 Muon reached 1.216× and 1.268×. On E32 the combined change lost the first group for both optimizers.

[Dense SiTU cache hints](masked_dense/refresh/evict/README.md) improved full training throughput by 0.69–0.86% across three seed-741 comparisons with identical 524-step histories. Both widths selected the hint in 32-trial searches.

[Dense update comparison](masked_dense/refresh/README.md) measured 18.8% faster NVFP4 steps at D512 and 4.4% at D1024 from batching Muon. Both precisions matched their original histories for 524 updates. With the same optimizer improvement, NVFP4 reached 1.193× MXFP8 at D512 and 1.239× at D1024. Retuning raised D1024 to 1.244×.

[Packing O in the attention epilogue](projection_direct/transfer/pipeline/attention/README.md) cost 1.42–1.50 µs for NVFP4 and slowed attention plus projection by 0.36–0.41 µs. MXFP8 gained about 1.5% from the same placement. Keep the separate NVFP4 pack. The D512 O forward target at 4K remains open.

[Frozen E128 inference](masked_e128/inference/README.md) reached 1.059–1.162× packed MXFP8 over five shapes, with 45.1% smaller snapshot storage. The compiled NVFP4 evaluations had higher masked-byte loss on both checkpoints at every shape.

[The loss breakdown across four encoders](masked_penalty.md) separates the validation format from differences in learned weights. Switching the same NVFP4-trained weights to the MXFP8 validation graph recovered 0.00109–0.00564 nats per hidden byte in the eight final three-seed means. A common readout left most of the dense Muon gap in place.

[Opt-in split-K for H512 dW](situ_sparsity/split_dw/README.md) accelerated backward by 6–15% in six compiled layer comparisons. E32 at 32K improved by 1.27% with AdamW and 0.43% with Muon plus AdamW. Reordered reductions changed the training histories.

**Active scope — bidirectional models only.** Use balanced routing for MoE. Apply the existing throughput, inference, stabilization and matched learning targets to bidirectional workloads. Earlier decoder studies are historical evidence. They do not qualify bidirectional learning or inference. The delayed causal router and indexed expert experiments are parked on the local branch `experimental/causal-qb`.

[Bidirectional dense training](masked_dense/README.md) on 18.2M and 96.8M encoders covers 24 complete runs. D1024 AdamW reached 1.397× over MXFP8. D512 needs faster model backward for both optimizers. D1024 Muon reached 1.49× in the model phases and 1.227× per complete update. Keep optimizer math fixed. [D512 dashboard](masked_dense/d512/index.html) · [D1024 dashboard](masked_dense/d1024/index.html)

**Training scope.** The [three accepted exceptions](checklist.md#accepted-performance-exceptions) are dense D768 H256 at 2K, routed E32 D512 H128 at 4K and single-call D512 O forward at 4K. E32 full-update work is deferred.

[Exact E32 optimizations](masked_e32/stack/README.md) improved 8K NVFP4 throughput by 5.7% with AdamW and 15.1% with Muon on seed 741. Updated MXFP8 controls put whole-step speed at 1.147× and 1.103×. At 32K the same E32 model reached 1.184× and 1.173× with schedules transferred from 8K. [E128 with fresh directional packing](masked_e128/packing/README.md) still reached 1.318× and 1.314×. Token count and optimizer packing explain only part of the difference. The next comparison should isolate projection and SiTU scheduling in the current E32 model.

[Bidirectional E128](masked_e128/README.md) cleared the complete-update target on all 24 timing groups across three seeds and both optimizers. E32 remains below the complete-update target. The models differ in optimizer packing, width, token count and schedules, so isolate those factors before attributing the speedup. [Explore timing and loss](masked_e128/index.html).

[Bidirectional E32 training](masked_e32/per_sample/README.md) now uses per-sample Sinkhorn with batch-wide QB and repair. NVFP4 reached 1.123× MXFP8 throughput with AdamW and 1.095× with Muon plus AdamW. The final loss gaps were +0.01401 and +0.01093. The [original batch-wide profile](masked_e32/profile/README.md) isolates embedding and shared weight-gradient costs.

Keep QK RMSNorm in every bidirectional run. The [fixed-QK comparison](masked_e32/stabilization/README.md) found higher native validation loss with TanhNorm, Derf and DyT on seed 741 for both precisions and optimizers. The [three-seed sink comparison](masked_e32/stabilization/README.md#sink-follow-up-with-three-seeds) widened the NVFP4 penalty on average with both optimizers.

The [E32 precision split](masked_e32/isolation/README.md) found that both groups contribute to the loss penalty. On AdamW, keeping the projections in MXFP8 reduced the mean penalty to 0.00547 while retaining 1.065× throughput. On Muon plus AdamW, the projection-only and SiTU-only penalties were similar. Neither isolated switch met the full-update throughput goal.

[Trained E32 inference](masked_e32/inference/README.md) reached 1.119–1.142× packed MXFP8 at 4K–8K. The separate short quota comparison nearly halved 128-token latency across formats and retained exact logits.

**Earlier decoder scope.** The E32 and E128 throughput and training studies use causal attention with batch-wide balanced routing. Future bytes can change earlier predictions. Treat these as throughput and matched precision studies for that routing policy. They do not establish autoregressive quality or incremental decoding parity. [Prefix checks and updated E32 router timings](quant_prep/e32_decoder/stack/profile/README.md)

[Combined E32 training](quant_prep/e32_decoder/stack/README.md) gained 3.0–3.1% over registered NVFP4 with exact AdamW histories. Against full MXFP8, complete updates reached 1.057–1.090×. Shared H512 backward remains near parity at both 4K and 8K.

[Tuning projection phases separately](projection_direct/transfer/retention/README.md) chose BF16 saves at 4K D512 O and QKV on both 5090s. At 8K D768 O, packing columns during forward saved more in backward and improved compiled joint throughput by 2.0–2.3%. [Cooperative dX](projection_direct/transfer/README.md) remains independently selectable.

[Registered E32 backward](quant_prep/e32_decoder/registered/README.md) improved isolated SiTU backward by 9.2–11.6% over generic NVFP4. Six-block AdamW steps improved by 0.49–0.77% across the two cards with exact agreement through 524 updates. 8K backward clears the MXFP8 target. The 4K E32 miss is an accepted exception.

[Trained E128 prefill with shared packed inputs](quant_prep/inline_gate/prefill/README.md) reached 1.089–1.133× packed MXFP8 and 1.017–1.046× previous NVFP4 on rotating inputs. All NVFP4 validation logits matched. Sharing added 0.32–1.42% over independent inline preparation at 512–1,024 tokens and was flat to slightly negative at 128. Both inference options remain opt-in.

[On-chip frozen forward](quant_prep/inline_gate/README.md) improved all ten small cases at 4–64 slots per expert. E32 lost to regular packing from 128 slots. [Independent tile and buffer tuning](quant_prep/inline_gate/tuning/README.md) is available with `tune_inline_situ=True`. All 12 held-out board and shape pairs beat separate packing, with little extra gain over fixed fusion. The [fused gradient maxima](quant_prep/gradient/README.md) saved about 1% of a 4K expert update but regressed 8K updates despite faster backward.

[Six-block E32 decoder](quant_prep/e32_decoder/README.md) recovered 48–88 µs per backward at 4K and 8K by restoring the E32 schedule to all six routed banks. The isolated gain translated to 0.34–0.71% faster updates over generic NVFP4. Against MXFP8, the AdamW decoder reached 1.039× at 4K and 1.056× at 8K. These are short, single-seed checks.

[Direct peak reduction](quant_prep/e32_peaks/README.md) and the [restored E32 backward schedule](quant_prep/e32_profile/README.md) reached 1.324–1.341× forward and 1.398–1.439× backward against full MXFP8 at 8K with current optimizer summaries. F+B improved 1.0–1.4% over the previous NVFP4 preparation at fixed backward. The AdamW-inclusive change reversed with construction and measurement order. The direct reduction is available in the experimental tuner. The specialized backward remains a compiled study.

[Splitting down-weight packing with current optimizer summaries](quant_prep/published/README.md) cleared both phase targets on E36 and E64. On E128 after 256 MiB intervening traffic it improved forward by 3.5–4.8% over serial packing, reaching 1.281–1.304× MXFP8. Direct reuse was mixed. Keep the search optional.

[Overlapping down packing with gate/up](quant_prep/gate/README.md) won six of ten fresh H128 searches. On E128 8K it added 1.27–2.51% forward and 0.66–1.01% combined over gate_stream. The single-grid GEMM experiment lost to overlap. Two close selections of other schedules regressed by 0.5–0.8% combined under compilation.

[Forward preparation search](quant_prep/README.md) added four dynamic H128 schedules. The 16-trial search improved E32 4K forward plus backward by 1.85–2.33% and E128 8K forward by 1.69–3.02%. Fresh forward remains under 1.35× MXFP8. The [short frozen input pack](stripes/direct/README.md) improved four of five unaligned inference pools on both GPUs.

[Dependent launch for D512 O](projection_direct/handoff/README.md) improved compiled forward plus backward by 3.6–3.7% over the wide-store Direct control. Against MXFP8, forward reached 1.238–1.259× and backward reached 1.400–1.471×. Forward remains below target.

[H128 training by weight preparation](pair_peak/README.md) separates fresh packing from optimizer-prepared operands. With prepared weights, E64 at 4K and E128 at 8K cleared both 1.35× targets. E32 at 4K still misses backward.

Keep AdamW and Muon as fixed controls in matched learning checks. Optimizer recipe development is outside the goal. Reuse the existing stabilization and multi-seed studies where their inputs and arithmetic still match.

| Priority | Decision | Evidence needed |
|---|---|---|
| P0 · Reusable kernels | Close gaps shared by several shapes in SiTU, routed experts, and QKV or output projections. Hold the optimizer recipes fixed. | Time both directions separately against full MXFP8. Include packing, report the weakest group and verify exact changes against the earlier implementation. |
| P1 · Complete training updates | Compare CUDA Graph replay, weight reuse and preparation changes shared by real models. | Include backward, routing, shared experts, gradients and optimizer. Report cold cost, steady throughput, memory and quality together. Compare like-for-like replay and ordinary compiled execution separately. |
| P2 · Trained-model inference | Test prepacked models through `rtx.inference()` at realistic small and large batches. | Compare quality and latency with prepacked MXFP8 and BF16 on identical inputs. Separate conversion, cold search, reload and warm forward. Retain small-input coverage. |
| P3 · Consolidation | Make proven schedules easy to reuse across layers and runs. | Check eager, fullgraph, graph replay, cache compatibility, snapshots and checkpoint behavior. Keep experimental numerical policies explicit. |

[Striped frozen H128 experts](stripes/README.md) improve small-pool inference across multiple shapes. The [cooperative D512 output projection](projection_direct/cooperative/README.md) still misses 1.35× forward. Keep it experimental and focus further projection work on shared packing or launch costs.

## Prior experiments

[Changing only the first Muon update](directional/writeback/selection/decoder/muon/rms/startup/README.md) improved [initial direction agreement](directional/writeback/selection/decoder/muon/rms/alignment/README.md) and early validation. Late 8K NVFP4 loss increased on all three seeds. Keep five iterations throughout. The earlier expert gradient substitutions used the shape multiplier. These comparisons used different update normalizations and should be interpreted separately.

[E32 learning rates by projection](directional/writeback/selection/decoder/muon/rms/relative/README.md) favor keeping the same LR on all three routed matrices. At fixed total step size, matching the initial percentage change raised 8K late loss by 0.02147 on NVFP4 and 0.02256 on MXFP8. Keep independent RMS 0.2 with the common LR.

[E128 per-matrix Muon](directional/writeback/holdout/rms/README.md) improved native loss and accuracy on every seed and both splits for NVFP4 and MXFP8. Keep RMS 0.2 for routed experiments. Full training retained 1.327× over matched MXFP8. Native NVFP4 still missed the equal-data bounds on both splits.

[Explicit per-matrix Muon RMS](directional/writeback/selection/decoder/muon/rms/exact/README.md) lowered loss on all 12 paired E32 runs. At 8K, the late NVFP4 gap to equally normalized MXFP8 widened to 0.00945. [Matching the total update RMS](directional/writeback/selection/decoder/muon/rms/global/README.md) recovered 72% of the 8K NVFP4 gain and 93% for MXFP8. The [CuTe implementation](directional/writeback/selection/decoder/muon/rms/cute/README.md) reproduced all 12 training runs. At 8K, per-matrix RMS added 1.80% to NVFP4 routed layer time. NVFP4 reached 1.413× forward, 1.450× backward and 1.161× including Muon against matched MXFP8. Keep independent scaling for D512 E32 quality studies. [Paired curves](directional/writeback/selection/decoder/muon/rms/exact/index.html) · [Step sizes and gradient spectra](directional/writeback/selection/decoder/muon/rms/README.md)

[Single-quantized gate/up dW inputs](directional/writeback/selection/decoder/muon/source/README.md) lowered gradient error on all six synthetic draws. Mean late loss rose on both pools. Keep the original packed inputs.

[Crossed E32 Muon precision](directional/writeback/selection/decoder/muon/directions/README.md) points to routed backward. With NVFP4 forward at 8K, switching backward to an MXFP8 surrogate recovered half the late loss gap. The effect varied by seed at step 1,000. The [gradient study](directional/writeback/selection/decoder/muon/gradients/README.md) found that expert weight gradients alone recovered 48% of the 8K gap and 82% at 4K. Keep the defaults while evaluating practical weight-gradient accuracy improvements. [Explore the paired changes](directional/writeback/selection/decoder/muon/gradients/index.html).

[E36 layer autotuning](training_tuning/e36/README.md) picked the fastest routed and shared schedules on both cards. The shared expert improved by 1.30× in isolation. Training gained 1.90% with AdamW and 1.70% with Muon. Muon passed both short-run bounds against the prior NVFP4 schedule. AdamW accuracy remains inconclusive.

[Post-warmup clipping](directional/writeback/selection/decoder/muon/clip/README.md) removed nearly all clipping outside the routed experts but widened the 8K E32 loss gap on all three seeds. Keep the limit at 1.0.

[Expert Muon at 4K and 8K](directional/writeback/selection/decoder/muon/README.md) compares the E32 precision gap under two matched optimizers. [Explore the paired trajectories](directional/writeback/selection/decoder/muon/index.html).

[Live E32 training](directional/writeback/selection/decoder/README.md) tests the six-way selection on a 49M decoder with AdamW at 4K and 8K. [Learning curves](directional/writeback/selection/decoder/index.html) · [E128 optimizer selection](directional/writeback/selection/README.md)

[Fused E32 input-gradient scaling](directional/writeback/transfer/finish/backward/gate/floor/README.md) saved one launch and improved backward in 32/32 groups over the previous NVFP4 schedule. Backward reached 1.408–1.434× full MXFP8 at 8K and 1.160–1.182× at 4K. Complete isolated AdamW updates improved by 0.46–0.62% on average.

[E32 gate scheduling and packing](directional/writeback/transfer/finish/backward/gate/README.md) cleared 1.35× full MXFP8 separately for forward and backward in all 24 groups at 8K. At 4K backward reached 1.139–1.140×. With the same gate schedule and balanced graph construction order, each AdamW writer beat fresh NVFP4 in 44 of 48 complete update groups. These are isolated routed layers.

[Independent E128 training](directional/writeback/holdout/README.md) reached 1.379× MXFP8 with AdamW and 1.344× with Muon on seeds 721–723. Native NVFP4 won all 30 late time comparisons. At fixed data, switching the final block to MXFP8 during Muon evaluation passed on the primary split and missed on the adjacent split. [Compare both splits](directional/writeback/holdout/index.html).

[Shared expert Hadamard weight preparation](directional/writeback/banks/shared_rht/README.md) saved just 2–6 µs across four layers when supplied for free. Separate launches lost on both cards. Keep it fused with the live operands.

[Grouped optimizer weight preparation](directional/writeback/banks/README.md) improved 32K E128 training over fresh NVFP4 packing by 1.62% with AdamW and 1.51% with Muon. Both packed paths matched exactly. The [earlier E32 comparison](directional/writeback/banks/e32/README.md) used the previous backward schedule.

[Earlier E32 backward scheduling](directional/writeback/transfer/finish/backward/README.md) improved all 16 paired groups over the compact writer. At 8K backward reached 1.317× and 1.370× full MXFP8. At 4K it reached 1.109–1.125×. The [larger pool screen](directional/writeback/transfer/overlap/README.md) found little benefit from transferring the two overlap decisions. Keep the current E64 and E128 backward schedules.

[Checked packed training and evaluation](directional/writeback/restart/README.md) reached 1.375× AdamW and 1.355× Muon over full MXFP8 at 32K on E128 with per-update range checks. The same-process restart reproduced both trajectories. Switching only the final block to MXFP8 during evaluation recovered half the loss benefit of switching all four blocks and narrowly passed the original Muon endpoint criteria. Native Muon still missed both. The independent study above found split sensitivity. [Compare seeds](directional/writeback/restart/index.html).

[Single-block AdamW scale publication](directional/writeback/transfer/finish/README.md) improved isolated H128 routed updates by 1.08–2.13% on E32 and 3.89–3.92% on E64 over fresh NVFP4. E64 passed both 1.35× phase targets over full MXFP8 on both cards. Before rescheduling, E32 backward reached only 1.004–1.011× at 4K and 1.251–1.253× at 8K despite having both weight layouts ready.

[Full decoder optimizer writeback](directional/writeback/model/README.md) improved 32K E128 training throughput over fresh directional NVFP4 by 1.02% with AdamW and 1.42% with Muon on seed 711. Training including metric readback reached 1.3747× and 1.3492× full MXFP8 before evaluation and logging. Live allocations after warmup fell by 124–126 MiB. The [three-seed delayed-scale study](directional/writeback/learning/README.md) passed the AdamW quality limits. Muon missed both, and fixed-token loss rose 0.00068 against fresh scales. The subsequent checked trainer above covers these two implementation risks for the fixed recipe.

[Exact Muon dual writeback](directional/writeback/muon/README.md) improved E128 routed throughput by 6.05–6.13% at 8K against fresh directional packing. Relative to full MXFP8 the complete update reached 1.250–1.257×. All eight forward and backward groups passed 1.35× when charging weight packing to Muon.

[Delayed dual-layout AdamW with explicit backward ordering](directional/writeback/order/README.md) improved routed throughput 5.71–5.74% against equally scheduled current directional packing at 8K on both RTX 5090s. The original unconstrained schedule gained only 0.66–0.76%. The two GEMM operands are produced once per update. Keep this separate from dynamic packing and full-model training scores.

[Independent row and column fits](directional/README.md) closed 65.5% of the E128 AdamW fixed-token loss gap and 10.1% for Muon. Common BF16 loss improved on average with both optimizers. Muon still missed both endpoint limits. On the [fused E128 trainer](directional/paired/README.md) all 16 wall-clock groups on seeds 712 and 713 exceeded 1.30× MXFP8, with less than 1% difference from square scaling on seed 711. Check transfer before changing defaults.

[Deferred H128 transposes](dual_fit/README.md) cleared 1.35× in both directions against full MXFP8 on E128 at 8K in all eight immediate-reuse groups. With a 256 MiB sweep only three forward groups cleared the goal. Against the existing NVFP4 schedule, complete Muon updates improved 0.12–0.28% on GPU 0 and regressed 0.39–0.51% on GPU 1. Keep the ordinary training schedule and the dynamic scorecard unchanged.

[Library routing and step overhead](price_layout/library/README.md) reproduced the E128 32K comparison at 1.3345× AdamW and 1.3040× Muon including validation and logging. Seven of eight groups cleared 1.30×. The weakest Muon group reached 1.29965×. Validation accounts for 99.3% of the extra wall time. The flat autotuner now has a fused pricing candidate. The full trainer still uses experimental graph rewrites.

[Expert-major routing](price_layout/README.md) improved E128 NVFP4 update throughput at 32K by 2.51% with AdamW and 2.35% with Muon. Applying the same layout to MXFP8 yielded 1.359× and 1.326× for training, or 1.335× and 1.304× including validation and logging. All eight wall groups passed 1.30× on seed 711. The weakest was 1.30021×. This supersedes the paired training timings below. The new layout remains experimental and fixed-token learning results are unchanged.

[Symmetric dense Muon](published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/projection_rng/finish64/live/paired/shared_dx/output/matched/muon/README.md) improved NVFP4 training by 1.41% at 32K on E128. Giving both formats this solver yielded 1.318× for training and 1.29664× including validation every 100 steps and logging. All four training groups cleared 1.30× and all four wall groups missed. This supersedes the earlier Muon timings below. AdamW is unchanged.

[Matched E128 reductions and logging](published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/projection_rng/finish64/live/paired/shared_dx/output/matched/README.md) improved the MXFP8 control by 1.67–1.68%. With both paths fused, NVFP4 reached 1.350× for AdamW and 1.315× for Muon during training. Including MXFP8 validation every 100 updates and local logging, the ratios were 1.326× and 1.294×. The earlier 1.347× and 1.312× wall ratios below used the original MXFP8 reduction.

[Fusing routed SiTU, the shared expert and the residual](published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/projection_rng/finish64/live/paired/shared_dx/output/README.md) saved 0.25–0.28 ms in forward per E128 update at 32K. Including validation and logging, NVFP4 reached 1.347× MXFP8 with AdamW and 1.312× with Muon. All eight groups cleared 1.30×. The pass matches the observed Torch 2.15 Inductor rounding order and stays experimental.

[E128 packed weight cache priority](published_grid/priority/README.md) improved isolated AdamW expert updates by 1.8–1.9% at 8K tokens. At 32K the four-block decoder lost 0.16% with AdamW and 0.25% with Muon. Keep ordinary stores for training. The 8K forward target remains open.

Keep QKV split by head and O whole. [Splitting O by input head](published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/projection_rng/output_heads/README.md) raised native late loss by 0.00310 on NVFP4 and 0.00394 on MXFP8. Both precisions lost accuracy on all three E128 seeds. NVFP4 still won all 15 late matched-time comparisons under each layout. Avoid using clipping frequency alone to choose Muon matrix boundaries.

[Averaging eight FP32 master snapshots](published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/projection_rng/average/README.md) improved loss and accuracy on all 60 E128 checkpoints. With equally averaged MXFP8 controls, the late Muon loss gap widened by 0.00049 and AdamW changed by +0.00006. Muon still missed both endpoint margins. At common MXFP8 evaluation the remaining loss gap also grew on the two replication seeds. Retain matched averaging for final scoring studies and focus precision work on the training trajectory.

The [E128 shared gradient fusion](published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/projection_rng/finish64/live/paired/shared_dx/README.md) cut NVFP4 backward by 0.23–0.24 ms and improved full updates by 0.86–0.87%. Including validation and logging, Muon reached 1.303× MXFP8 with three of four groups above 1.30×. AdamW reached 1.335× with all four above target. This remains an experimental 32K graph rewrite.

Keep the trained square weight scales in frozen H128 experts. The [row-scale comparison](trained_inference/transfer/prefill/e128/row/README.md) cut squared weight error by 39–41% on E128, with small held-out loss changes. On E32 accuracy fell in five of six runs despite lower mean loss for both optimizers.

The [short mixed prefill study](trained_inference/transfer/prefill/e128/short/mixed/README.md) recovered 29–48% of the NVFP4 loss gap by keeping final QKV and the final experts in MXFP8. Across 64 rotating inputs at 128 and 512 tokens, this ran 3.2–5.9% faster than full MXFP8. Three of four accuracy intervals include zero. Keep the placement experimental.

The [short E128 prefill comparison](trained_inference/transfer/prefill/e128/short/README.md) improved complete NVFP4 throughput by 3.95–5.58% at 128 and 512 tokens. The 16-row schedule beat packed MXFP8 by 2.09–6.87% with identical scores to prior NVFP4. MXFP8 remained more accurate. The candidate is available in frozen H128 inference, including optional shared input reuse.

The [paired E128 loop](published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/projection_rng/finish64/live/paired/README.md) measured 1.313× Muon and 1.347× AdamW through training metric readback. With MXFP8 validation every 100 updates and flushed local logging, the ratios fell to 1.292× and 1.322×. Validation accounts for nearly the entire difference.

The [E128 64-update finish](published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/projection_rng/finish64/README.md) isolated training from evaluation. Keeping NVFP4 training and evaluating in MXFP8 passed both frozen endpoint limits on Muon and AdamW. On Muon it lowered mean late loss by 0.00283. Switching the last 64 training updates added only 0.00013 more improvement and cost 0.71% of warm training time. Fully NVFP4 evaluation still missed both Muon limits. Use the actual deployment precision for reporting.

In the [E128 expert placement study](trained_inference/transfer/prefill/e128/experts/README.md), switching the final shared and routed experts plus final QKV to MXFP8 recovered 33–46% of the prefill loss gap at 4K–8K. This added 18.19 MiB and 2.85–3.57% latency over NVFP4 while retaining 1.103–1.143× the throughput of full MXFP8. This result covers one checkpoint per optimizer.

In the [E128 projection placement study](trained_inference/transfer/prefill/e128/projections/README.md), using MXFP8 only for final QKV captured 70–92% of the final attention pair’s loss improvement at 4K–8K. Latency increased 1.17–1.59% on these two checkpoints. Using MXFP8 for all attention projections improved accuracy in all ten comparisons and cost 7.73–10.36% latency at 4K–8K. Keep both choices experimental.

The [last-block E128 comparison](published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/projection_rng/last_forward/README.md) kept NVFP4 backward and changed just the final QKV and O forward to MXFP8. Muon missed both endpoint margins and regressed on common BF16 loss for all three seeds. Keep its original NVFP4 recipe. With AdamW the mean late gap fell by 27.4%, largely from seed 712. Both variants passed AdamW margins. Check new orders before changing defaults.

The [native CUDA rounding comparison](tail/precision/batch/speed/thorough/update/native/README.md) clears all nine selected D512 layer cases at 8K, 16K and 32K. Full Muon updates reach 1.221×, 1.313× and 1.347× MXFP8. At 8K, work after backward takes 36% of NVFP4 update time. E32 dynamic experts remain below the phase targets on both 5090s.

The [full update timing audit](published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/projection_rng/transfer/README.md) found 1.306× MXFP8 at 32K and 1.334× at 64K on the four-block E128 model. Copies and host metric collection added about 14 µs per NVFP4 update. Clipping and optimizer work cost 6.46–6.65 ms.

[Direct seed reuse in projections and SiTU](published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/projection_rng/README.md) lifted complete 32K E128 training to **1.313× MXFP8 with Muon and 1.345× with AdamW** over three seeds per optimizer. All eight interleaved groups and 173/174 sustained windows cleared 1.30×. The implementation preserved all 23,368 overlapping NVFP4 training triplets. Fixed-token quality is unchanged. The pass is specific to the measured Torch 2.15 Inductor graphs and remains experimental.

The [corrected E128 comparison](published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/neighbors/README.md) across three seeds per optimizer reached 1.294× with Muon and 1.322× with AdamW for ordinary NVFP4 at 32K. Both optimizers beat MXFP8 on loss and accuracy at every late matched GPU-time reading. At fixed tokens Muon missed the endpoint margins. Neighboring QKV and O scales closed 20.7% of the late native loss gap for AdamW and 2.7% for Muon. The change missed the common BF16 matched-time criterion on both. Retain ordinary 4/6.

The [E128 32K training comparison](published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/learning/README.md) found lower loss and higher accuracy with NVFP4 at all 30 late matched-time readings. The fixed-token endpoint passed the AdamW margins and missed both Muon margins. A [paired QKV schedule comparison](published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/README.md) with corrected Muon norm reductions reached 1.288× at 32K and 1.312× at 64K. The 32K gap is 0.292 ms per update at fixed MXFP8 time.

Agreed for the two HOME RTX 5090s, 24 December 2026. Optimize **time to matched held-out quality**. Keep the [original per-direction scorecard](coverage.csv) intact at 24/30, including 16/18 at 8K tokens and above. A perfect score is no longer a prerequisite for progress. Record every regression and keep the faster fallback for shapes that lose.

The [E128 batch and depth tests](published_grid/model/batch/dx/banks/scale/README.md) recovered 33 ms from 64K routing for both formats. Doubling depth lifted the 32K speedup to 1.247×. Keep 32K as the main E128 comparison. The [64-channel expert scratch study](published_grid/model/batch/dx/half/README.md) lifted E64 32K to 1.353× and E128 64K to 1.256×. Keep 128-channel scratch for E128 32K. After [sharing the SiTU output gradient](published_grid/model/batch/dx/share_dy/README.md) in both formats, E128 needs 1.00 ms per update at 32K and 1.32 ms at 64K to reach 1.30× at the measured MXFP8 times.

The [BF16 router projection](published_grid/model/batch/dx/rotary_tiles/README.md) reduced the E128 gap to 0.70 ms at 32K and 0.64 ms at 64K. The [three-seed comparison](published_grid/model/batch/dx/rotary_tiles/learning/README.md) improved native loss and accuracy at equal time in all three Muon pairs and two of three AdamW pairs. AdamW accuracy fell by 0.056 percentage points at equal tokens. Keep this optional and retain the single-tile inverse RoPE baseline for now.

## Order of work

[Grouped dense Muon](published_grid/model/batch/dx/rotary_tiles/dense_muon/README.md) improved complete NVFP4 throughput by 2.59% at 32K and 1.42% at 64K with exact state checks on seed 711. A later seed exposed a BF16 norm rounding difference. Restoring the per-layer reduction extents recovered all 3,000 steps of the original history. Giving both formats the same solver brings E128 to 1.277× and 1.292× respectively.

[SiTU hidden gradient panels](published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/README.md) lifted E128 to 1.286× and 1.312×. The 64K median clears 1.30× with one of four groups just below it. The registered schedules repeated at 1.286× and 1.313×. At 32K this left a 0.324 ms gap per step at fixed MXFP8 time. Standalone winners slowed the complete 32K decoder by 0.192 ms. These are the fixed schedules used in the [three-seed training comparison](published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/learning/protocol.md).

[Cycling routed weight scales](scale_cycle/README.md) reduced the squared error of averaged frozen decodes but did not improve matched-token training. Across three E128 seeds per optimizer, mean native loss changed by +0.000165 with Muon and +0.000144 with AdamW. Keep ordinary 4/6.

The [precision gap review](precision_gap.md) separates absolute learning improvements from reductions in the matched NVFP4 penalty.

The [trained E128 prefill comparison](trained_inference/transfer/prefill/e128/README.md) reached 1.138–1.185× packed MXFP8 at 4K–8K on two checkpoints. MXFP8 won at 128 tokens. The optional input search improved the full model by 0.63–1.64% with matching compiled outputs. Keep measuring validation loss separately because NVFP4 had higher loss on both checkpoints at every shape.

## H128 sparse training

The [dynamic E32 study](compact_banks/README.md) added a 4K tuning candidate that gained 2.1–2.8% in forward and 1.2–1.6% in forward plus backward. Both directions still miss 1.35× MXFP8. Keep the original 8K scan. Overlapping gate gradients gave little joint improvement. The [parallel dY schedule](compact_banks/dy/README.md) improved 8K backward by 2.0–2.2% in the compiled benchmark. The eager tuner selected serial. The [58 follow-up schedules](compact_banks/early_x/README.md) found no reliable gain from changing the derivative or overlapping the final X pack. Keep the joined pack. The [112 dX schedules](compact_banks/dx/README.md) found only 0.24–0.34% higher 8K backward throughput from using spare dW warps. Keep the separate reduction. A larger gain would require avoiding the 32 MiB temporary or changing the preparation work.

The [32K Muon replication](published_grid/model/batch/dx/learning/README.md) favors NVFP4 at equal GPU time in all six model and seed pairs. Matching both MXFP8 endpoint metrics took 10.4–13.9% less measured GPU time on E64 and 6.9–13.9% less on E128. At equal tokens MXFP8 led by 0.00742 loss on E64 and 0.00780 on E128. E64 narrowly missed the preset loss test, while E128 passed both bounds. Keep the earlier small-pool result separate. This is evidence for the combined 32K recipe, which also changes data order and kernel schedules. The later direct seed study above cleared 1.30× on E128 at 32K.

The [16K and 32K follow-up](published_grid/model/batch/README.md) cleared both directional targets for all four layer types on the two larger pools. Whole updates reached 1.128–1.212×. At 32K the new routing and panel paths improved absolute NVFP4 throughput by 16.8% on E64 and 40.5% on E128. The [attention comparison](published_grid/model/batch/attention/README.md) lifted 32K updates to 1.260× and 1.184× with paired QK and direct dQKV packing. Keep deterministic BF16 attention for the next comparison at sequence length 512. The [aligned tied head](published_grid/model/batch/prenorm/README.md) brings the 32K results to 1.265× and 1.192×. Compare against the aligned head in both arms. Use the regenerating QKV prenorm for memory-constrained testing. Keep the slower FFN residual experiment off. The [dX panels, BF16 scatter and striped token transpose](published_grid/model/batch/dx/README.md) reached 1.306× on E64 and 1.221× on E128 with identical training histories. E64 repeated at 1.306× on the same GPU with a narrow margin. Keep the claim specific to this recipe. The [shared input comparison](published_grid/model/batch/dx/banks/README.md) brought E128 to 1.231× with 1.296× in forward plus backward. Focus on the remaining E128 gap of 1.84 ms, including backward preparation and costs shared across formats such as routing and Muon. Savings common to both arms will improve absolute speed more than the precision ratio. Keep the earlier small pools in regression coverage.

The [decoder investigation](published_grid/model/README.md) found 11.3–12.1% faster NVFP4 updates with cached column reductions and wider quota selection. Use the same routing plan for both formats. The [CuTe expert solver](published_grid/model/muon/README.md) then improved full NVFP4 Muon updates by 20.3–29.4% over batched PyTorch while preserving the five-step trajectory. Use it for both precisions in H128 studies at D768 and D1024. With the [ordered byte embedding, fused QK and tuned shared experts and projections](published_grid/model/front/README.md), the precision advantage grew to 10.3–11.2% on these models. The schedule changes preserve the fused trajectory. The QK change itself alters reduction order. In the [three-seed comparison](published_grid/model/learning/README.md), E128 Muon still trails on late loss and accuracy at equal GPU time across all seeds. E64 Muon is sensitive to checkpoint choice. Prioritize [complete forward and backward performance](throughput.md) and repeat promising quality changes with independent data orders.

## D1024 training at measured GPU time

The [two-seed learning comparison](tail/precision/batch/speed/thorough/learning/README.md) reached 1.325–1.334× on Muon 32K and 1.390–1.399× on AdamW 16K over 1,195 timed updates. At equal GPU time NVFP4 trained on more data and improved both loss and accuracy on all five late observations per seed and recipe. At equal targets the native loss gap was +0.00884 for Muon and +0.01473 for AdamW. AdamW varied substantially between seeds. Replicate across independent orders before recommending a default.

## Qualified implementation for D512 studies

The [D512 token panels](tail/precision/batch/speed/thorough/adjoint/README.md) clear both SiTU phase goals at 8K, 16K and 32K. The 8K margin is narrow. With [ordered embedding and fused QKV backward](tail/precision/batch/speed/thorough/update/README.md), full Muon updates pass at 16K and 32K with 1.308× and 1.325×. Keep the separate QKV kernels at 8K where ordered embedding alone reaches 1.216×. Keep these schedules experimental. The [32K QKV tile ordering](tail/precision/batch/speed/thorough/update/stripes/README.md) clears both phase goals on both 5090s.

The [D512 training comparison](tail/precision/batch/speed/thorough/update/learning/README.md) across 16K and 32K with each optimizer favors NVFP4 for time to held-out quality. Across the four pairs it saved 8.4–16.8% of steady GPU time to the sampled MXFP8 endpoint. MXFP8 still leads at matched targets. Repeat with independent data orders and multiple seeds per batch size before generalizing.

The [full update comparison](tail/precision/batch/speed/README.md) reaches 1.30× on D1024 with AdamW at 16K and Muon at 32K on both boards. Keep the D512 8K and D1024 16K Muon misses visible. The faster D512 path changed training trajectories and remains opt-in. In the [shuffled replication](tail/precision/batch/horizon/orders/README.md) the original V/O mixed path lost its small native advantage at equal projected time. Using the same trained weights with an MXFP8 readout improved loss on all four seeds.

The [SiTU weight-gradient follow-up](tail/precision/situ_dw/README.md) recovered 29.5% of the mean native loss gap. Treat it as a diagnostic because it duplicates both projections. The [saved-operand probe](tail/precision/step_loss/saved/README.md) gave little support to increasing only the precision of the final down weight gradient. [Expanding the gate/up scale search and restoring aligned gain](tail/precision/step_loss/gate/README.md) gave an uncertain 4.7% recovery and slowed forward. Keep ordinary 4/6.

[Selective MXFP8 forward](tail/precision/mixed/README.md) recovered 24.6% of the late loss gap from gate/up and 30.9% from V and O, with all hidden backward GEMMs in NVFP4. Each intervention improved loss on four of four seeds. Combining them recovered 27.7% and missed both frozen quality margins. Keep these policies experimental. [Doubling the batch at fixed data and LR](tail/precision/batch/README.md) left the gap open. [Longer training with a fixed time budget](tail/precision/batch/horizon/README.md) put the mixed V/O recipe near parity. Check independent token orders and routed training before drawing conclusions about generalization. Test MXFP8 readout on the same trained weights to separate deployment precision from learned quality.

Use [matched rounding streams](tail/precision/directions/README.md) to isolate projection arithmetic. The late loss gap from changing both projection passes with NVFP4 SiTU fell from 0.00421 to 0.00228 when we controlled the draws. [Head-wise Muon](tail/precision/head_muon/README.md) improves learning at both projection precisions. Use it on both sides of the next D512 comparison and retain the whole-matrix reference. The gain depends on the training window. The selective forward study times full updates with both arms using per-head Muon. It does not isolate the cost of changing the optimizer layout.

In the [four-way comparison](tail/precision/cross/README.md), NVFP4 SiTU with MXFP8 projections offered the better mean tradeoff among the two mixed recipes. It gained 3.13% per board and saved 79 MiB. Its endpoint loss and accuracy bounds still missed the control margins. Keep the recipe experimental.

Skip [full MXFP8 warmup](tail/precision/warmup/README.md) for this configuration. The early gain vanished by update 2,000 and the transition added peak memory. [Testing QKV and O separately](tail/precision/split/README.md) bought another percentage point of throughput over SiTU alone. Neither passed the frozen quality criteria.

The [16-block prenorm study](tail/precision/README.md) found a 5.0–5.1% gain in full update rate against genuine MXFP8. Neither frozen endpoint margin passed. [Changing the last four blocks](tail/grid/README.md) did not sustain a benefit over ordinary 4/6. Keep the FP32 RoPE table fix. Its reruns reproduced both earlier NVFP4 trajectories exactly.

Use [grouped five-iteration Muon](projection_direct/grouped_muon/README.md) in matched D512 training experiments on HOME. It reproduced the original deterministic trajectories while speeding up complete training by 17.0–17.6% with CUDA Graphs. Keep the stock controls available. Verify the actual update sequence before extending grouping to another model shape or hardware and library combination.

The [forward correction study](projection_direct/forward_correction/README.md) found a repeatable reduction in held-out loss from retaining the first-order activation and weight quantization errors on QKV and O. Keep the two extra NVFP4 products as a quality reference. The [V and O combination](projection_direct/forward_correction/selective/README.md) retained 95% of the late gain at 2.51–2.53× the original projection forward time. The [one-pass rotation and scale study](projection_direct/hadamard_fit/README.md) did not identify a reliable alternative. The [mixed projection study](projection_direct/forward_correction/mixed/README.md) found little advantage from splitting V out of QKV. Keep QKV together. Use MXFP8 forward with direct NVFP4 backward as a quality comparison alongside ordinary NVFP4 and full MXFP8 projections.

The [larger grouping study](projection_direct/matrix_muon/README.md) found device-specific gains at D768, a slowdown at D1024 and a state mismatch on MoE 307M. Use stock updates outside verified cases.

The [trained D512 inference study](trained_inference/README.md) verified complete prefill from token IDs to logits on four checkpoints. Calibration improved loss with unchanged packed projection storage. Keep the offline fit experimental. [Larger dense and routed checkpoints](trained_inference/transfer/README.md) improved on just 6/12 readouts with fitting. [Trained E32 prefill](trained_inference/transfer/prefill/README.md) gained 12–13% against packed MXFP8 at 8K, with 44.5% lower model storage and a 0.00437 loss penalty. At 128 tokens, include segmented quotas in both arms. Check transfer across more pool sizes and expert counts before changing router defaults.

## Work to defer

- Keep [8+2 Muon](tail/precision/head_hybrid/README.md) experimental. Full-matrix coverage added about 20% per update. The QKV-only intervention in blocks 2–16 showed no conclusive late benefit over the per-head five-step baseline.

- Keep [five Muon iterations on Q/K/V/O](projection_direct/updates/README.md). Three improved replay throughput by about 10% but worsened held-out loss and accuracy on all four seeds in both precisions. Preserve the five-iteration arithmetic when optimizing the implementation.
- Do not extend [forward RHT16 for D512 QKV and O](projection_direct/rotation/README.md) to more shapes. Both fixed and refreshed signs worsened common BF16 validation loss on all four paired Muon seeds. This decision covers only the forward intervention. Backward rotations remain a separate policy.
- Reopen an individual phase miss when a representative model profile shows it matters, an inference workload depends on that forward path, or one implementation helps several shapes. Avoid dedicated sub-4K MoE training tuning.
- The [126-run stabilization study](stabilization/README.md) found no consistent architectural remedy across optimizers. Keep RMSNorm, QK norm and no sink as the study control. Revisit only with a specific mechanism to test.
- Reuse the [five-model matrix](matrix/README.md) and [3,000-step comparisons](factorial/README.md) when their inputs and recipes match. Expand across models and both optimizers for promising candidates or a proposed default change.
- Prefer [schedule reuse](training_tuning/README.md) over larger routine search budgets. Extend a search when its likely savings repay the extra cold time.

## What the six misses cost

The time columns estimate how much of each layer's median latency needs to disappear to reach the original phase target. Each estimate uses the larger of zero and the candidate p50 minus the matched MXFP8 p50 divided by the target. It assumes the other phase stays unchanged. The ranges cover the two boards where available. Measured speedups use paired groups. One slow group can fail the gate even if the median time gap is zero.

| Workload | Policy | F+B vs MXFP8 | F gap µs | B gap µs | Recommendation |
|---|---|---:|---:|---:|---|
| D768 H256 dense, 2K | Original | 0.993× | 7.66 | 9.81 | Keep MXFP8 available for this narrow shape. |
| E32 D512 k4, 4K | Normalized 4/6 nearest | 1.294–1.310× | 1.99–2.46 | 1.27–2.08 | Accept shared improvements. Skip a dedicated schedule for now. |
| E32 D512 k4, 8K | Normalized 4/6 nearest | 1.452–1.461× | 0 | 0 | Weakest forward group 1.347×. Prioritize longer learning checks. |
| E64 D1024 k8, 4K | Normalized one pass | 1.644–1.679× | 2.30–4.14 | 0 | Avoid moves that trade more backward time for the forward threshold. |
| E128 D768 k4, 8K | Normalized one pass | 1.626–1.646× | 16.35–16.70 | 0 | Revisit if a common weight pack improves several banks or this exact workload dominates a model. |
| D512 output projection, 4K | Direct with dependent launch | 1.359–1.410× | 0.58–0.64 | 0 | Retain both wide and cooperative schedules. |

Sources are the [dense and projection timings](scorecard.csv), [normalized bank comparisons](one_pass/timings.csv) and [E32 rounding comparisons](axis_fit/timings.csv). The normalized rows have explicit input and weight range assumptions, and the E32 rows change backward scale rounding. Neither policy replaces the dynamic training controls. Training speed here excludes the optimizer and router. Inference has a separate [forward-only comparison](frozen.md).

## Why the largest forward gap can wait

The [optimizer study](publish/results.csv) measured E128 with one microbatch per update. Publishing summaries from AdamW achieved 1.141× forward and 1.015× over the complete expert update. For Muon it achieved 1.070× and 1.005×. Those are measured gains against rescanning under the same optimizer on each board. They are a separate policy from the normalized comparison above.

For scale, saving 16.35–16.70 µs in an expert update lasting 1.14 ms or 2.76 ms would remove roughly 1.5% or 0.6% of its time respectively. This is an illustration across studies. A matched end-to-end model measurement would be needed to claim that saving. [Deferring the transpose](h128_refresh/README.md) already improved forward while slowing joint execution on every tested shape.

## Cold search cost

The [module tuning measurements](training_tuning/README.md) support spending effort on reusable schedules. For example, D768 output projection saved 14–16 µs per layer call on both boards. Even with that gain, one cold search costs roughly 420,000–450,000 calls of savings. Use the same plan across repeated layers and runs. Skip a dedicated search for short jobs unless the shape already has a measured plan.
