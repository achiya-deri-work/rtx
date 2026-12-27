# NVFP4 speed and training qualification

[Goal summary and limits](summary.md) · [Tuned encoder results](tuned_encoders/README.md)

[Current bidirectional checklist](checklist.md) · [Active full-update scorecard](bidi_active.csv) · [Earlier scorecard including E32](bidi_targets.csv) · [D1024 Muon qualification](masked_dense/refresh/confirm1024/README.md)

**Replaying historical reports.** The [raw traces](raw_traces.tar.xz) bundle
1,494 individual run records. The [inventory](.gitignore) lists their exact
paths relative to this directory. Summary tables, linked evidence and test
fixtures remain available directly. To rerun an analysis that reads these
records, run the following from the checkout root with GNU tar. It preserves
any existing local copies.

```bash
tar -xJf docs/nvfp4_goal/raw_traces.tar.xz -C docs/nvfp4_goal --skip-old-files
```

The archive contains the original bytes from `b5c75ef`. Its SHA-256 is
`be040c4caa54d0956e7bea4b6325984a7acc8f30220e54e5e66086510a73582f`.
Use a fresh output directory for new measurements. Git ignores only the
listed paths in this study.

The full training target is **1.25× matched MXFP8**. All 96 timing groups cleared it across four active bidirectional models, two optimizers and three seeds. The minimum was 1.2533×. E32 is deferred. [D512 with overlapping backward products](masked_dense/refresh/overlap/README.md) reached 1.257× with Muon and 1.359× with AdamW. The kernel thresholds remain separate.

[Layer-local E128 routing](masked_e128/depth8/restart/layer/README.md) reproduced the 331M checkpoint trajectory under both optimizers. This fixed 64 × 512 policy is opt-in.

[Where NVFP4 gradients diverge](gradient_diagnosis.md) traces the early V spikes through O, the later directional differences through Muon, and which changes actually helped validation.

**Active scope — bidirectional models only.** Use balanced routing for MoE. Apply the existing throughput, inference, stabilization and matched learning targets to bidirectional workloads. Earlier decoder studies are historical evidence. They do not qualify bidirectional learning or inference. The delayed causal router and indexed expert experiments are parked on the local branch `experimental/causal-qb`.

[Bidirectional E32 training](masked_e32/README.md) uses the existing balanced policy with hidden targets. The separate 64×64 shared weight-gradient test gained 14.8–16.7% in isolated backward.

**Earlier decoder scope.** The E32 and E128 throughput and training studies use causal attention with batch-wide balanced routing. Future bytes can change earlier predictions. Treat these as throughput and matched precision studies for that routing policy. They do not establish autoregressive quality or incremental decoding parity. [Prefix checks and updated E32 router timings](quant_prep/e32_decoder/stack/profile/README.md)

[Combined E32 training](quant_prep/e32_decoder/stack/README.md) gained 3.0–3.1% over registered NVFP4 with exact AdamW histories. Against full MXFP8, complete updates reached 1.057–1.090×. Shared H512 backward remains near parity at both 4K and 8K.

[Tuning projection phases separately](projection_direct/transfer/retention/README.md) chose BF16 saves at 4K D512 O and QKV on both 5090s. At 8K D768 O, packing columns during forward saved more in backward and improved compiled joint throughput by 2.0–2.3%. [Cooperative dX](projection_direct/transfer/README.md) remains independently selectable.

[Registered E32 backward](quant_prep/e32_decoder/registered/README.md) improved isolated SiTU backward by 9.2–11.6% over generic NVFP4. Six-block AdamW steps improved by 0.49–0.77% across the two cards with exact agreement through 524 updates. 8K backward clears the MXFP8 target. Forward and 4K backward remain open.

[Goal checklist and outstanding workloads](checklist.md)

[Dependent launch for D512 O](projection_direct/handoff/README.md) improved compiled forward plus backward by 3.6–3.7% over the wide-store Direct control. Against MXFP8, forward reached 1.238–1.259× and backward reached 1.400–1.471×. Forward remains below target.

[H128 training by weight preparation](pair_peak/README.md) separates fresh packing from optimizer-prepared operands. With prepared weights, E64 at 4K and E128 at 8K cleared both 1.35× targets. E32 at 4K still misses backward.

[Current priorities](priorities.md) keep the optimizer recipes fixed. [Frozen H128 experts](stripes/README.md) now cover 17–48 slots with 16-row stripes. [Cooperative D512 projection](projection_direct/cooperative/README.md) passed backward but missed forward on both cards.

[Muon on update one](directional/writeback/selection/decoder/muon/rms/startup/README.md) tests three Newton–Schulz iterations at startup against five throughout. [Compare early and late scores](directional/writeback/selection/decoder/muon/rms/startup/index.html).

[Relative expert updates](directional/writeback/selection/decoder/muon/rms/relative/README.md) compare four ways to allocate Muon updates across gate, up and down. [Interactive results](directional/writeback/selection/decoder/muon/rms/relative/index.html)

[E128 expert Muon with RMS 0.2](directional/writeback/holdout/rms/README.md) compares 18,000 new updates with the original shape-scaled controls. [Interactive learning curves](directional/writeback/holdout/rms/index.html)

[Expert Muon at 4K and 8K](directional/writeback/selection/decoder/muon/README.md) compares the E32 precision gap under two matched optimizers. [Explore the paired trajectories](directional/writeback/selection/decoder/muon/index.html).

[Live E32 training](directional/writeback/selection/decoder/README.md) tests the six-way selection on a 49M decoder with AdamW at 4K and 8K. [Learning curves](directional/writeback/selection/decoder/index.html) · [E128 optimizer selection](directional/writeback/selection/README.md)

[Optimizer-prepared SiTU schedule selection and convergence](directional/writeback/selection/README.md) covers full E128 training and the E32 graph-local check.

[Direct E32 gradient maxima](directional/writeback/transfer/finish/backward/gate/floor/adjoint/README.md) improved backward in 32/32 groups. The complete isolated update gained 0.24–0.36% at 4K and lost 0.06–0.17% at 8K. Keep the previous 8K schedule.

[Fused E32 input-gradient scaling](directional/writeback/transfer/finish/backward/gate/floor/README.md) saved one launch and improved backward in 32/32 groups over the previous NVFP4 schedule. Backward reached 1.408–1.434× full MXFP8 at 8K and 1.160–1.182× at 4K. Complete isolated AdamW updates improved by 0.46–0.62% on average.

[E32 gate scheduling and packing](directional/writeback/transfer/finish/backward/gate/README.md) cleared 1.35× full MXFP8 separately for forward and backward in all 24 groups at 8K. At 4K backward reached 1.139–1.140×. With the same gate schedule and balanced graph construction order, each AdamW writer beat fresh NVFP4 in 44 of 48 complete update groups. These are isolated routed layers.

[Independent E128 training](directional/writeback/holdout/README.md) reached 1.379× MXFP8 with AdamW and 1.344× with Muon on seeds 721–723. Native NVFP4 won all 30 late time comparisons. At fixed data, switching the final block to MXFP8 during Muon evaluation passed on the primary split and missed on the adjacent split. [Compare both splits](directional/writeback/holdout/index.html).

[Shared expert Hadamard weight preparation](directional/writeback/banks/shared_rht/README.md) saved just 2–6 µs across four layers when supplied for free. Separate launches lost on both cards. Keep it fused with the live operands.

[Grouped optimizer weight preparation](directional/writeback/banks/README.md) improved 32K E128 training over fresh NVFP4 packing by 1.62% with AdamW and 1.51% with Muon. Both packed paths matched exactly. The [earlier E32 comparison](directional/writeback/banks/e32/README.md) used the previous backward schedule.

[Earlier E32 backward profile and stream scheduling](directional/writeback/transfer/finish/backward/README.md) improved backward by 6.1–10.8% over prepacked NVFP4. At 8K both cards cleared 1.35× MXFP8 for forward plus backward. Only GPU 1 cleared it separately for backward.

[Why prepacked backward slowed](directional/writeback/order/README.md) · [H128 transfer to E32 and E64](directional/writeback/transfer/finish/README.md) · [E128 checked training and restart](directional/writeback/restart/README.md) · [Evaluation dashboard](directional/writeback/restart/index.html)

[25 December field report](field_report.md) covers full-update timing, paired learning, component gaps and trained inference.

The [E128 64-update finish](published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/projection_rng/finish64/README.md) isolated training from evaluation. Keeping NVFP4 training and evaluating in MXFP8 passed both frozen endpoint limits on Muon and AdamW. On Muon it lowered mean late loss by 0.00283. Switching the last 64 training updates added only 0.00013 more improvement and cost 0.71% of warm training time. Fully NVFP4 evaluation still missed both Muon limits. Use the actual deployment precision for reporting.

[Current throughput by component and complete update](throughput.md) · [Overall status and all 30 shapes](overview.md) · [Current priorities](priorities.md)

[32K H128 learning dashboard](published_grid/model/batch/dx/learning/index.html) · [Frozen protocol](published_grid/model/batch/dx/learning/protocol.md). Audited pairs compare native and common BF16 validation at equal data and measured training time for Muon and AdamW.

[H128 expert gradients](published_grid/model/batch/dx/README.md) brought the 32K E64 training update to **1.306× MXFP8** and E128 to **1.221×**. The two models reproduced their previous training and validation readings in each precision.

[Aligned output head and QKV prenorm](published_grid/model/batch/prenorm/README.md) reached 702k and 918k targets/s on the two H128 models at 32K tokens. Regenerating columns retained almost the same throughput and reduced peak memory.

[Paired QK and direct dQKV packing](published_grid/model/batch/attention/README.md) raised 32K H128 Muon updates to 1.260× and 1.184× on E64 and E128. Fused gradient preparation was 1.56× faster on both. The separate tuned MXFP8 attention core changed full updates by less than 0.3% at sequence length 512.

[Large H128 MoE training pools](published_grid/model/batch/README.md) reached 1.128–1.212× over MXFP8 at 16K and 32K after widening E128 column selection, splitting Sinkhorn writes and narrowing down panels. The four measured components pass both phase targets on each model and batch in isolation. Complete training remains below 1.30×.

[H128 fused QK and schedule tuning](published_grid/model/front/README.md) reached 1.112× on E64 and 1.103× on E128 against matched MXFP8. The E128 H512 shared expert now passes both phase targets. The E128 routed bank still misses forward.

[H128 learning at equal data and GPU time](published_grid/model/learning/README.md) covers 24 runs and three seeds. NVFP4 reached 1.074–1.117× whole-step throughput. At equal time, E128 AdamW improved late loss on all seeds, E128 Muon and E64 AdamW trailed on all seeds and E64 Muon was mixed. [Compare the curves](published_grid/model/learning/index.html).

[Five-step CuTe Muon for H128](published_grid/model/muon/README.md) improved complete NVFP4 training by 20.3% on E64 and 29.4% on E128 with identical training histories and checked states. With that solver in both formats, NVFP4 reaches 1.082× and 1.076× MXFP8 respectively.

[Complete H128 MoE training](published_grid/model/README.md) found 11.3–12.1% faster NVFP4 updates using cached Sinkhorn columns and wider quota selection. MXFP8 also benefits. With the faster router in both formats the 124M AdamW and 166M Muon models reach 1.115× and 1.059× respectively, below the 1.30× complete-update target.

[H128 with current optimizer summaries](published_grid/README.md) clears the E64 training targets on both cards with both optimizers under immediate reuse. E64 narrowly misses under intervening traffic. E128 forward remains below target. The original full-rescan scorecard stays separate.

[D512 projection autotuning](training_tuning/full_n/README.md) compares eight candidates per format on both 5090s. See also the [original source instructions](training_tuning/full_n/README.md#earlier-source-checks) to reproduce the earlier D512 training reports.

[Complete dense training throughput](tail/precision/batch/speed/README.md) compares tuned NVFP4 and MXFP8 on both HOME boards. [Shuffled training and mixed readouts](tail/precision/batch/horizon/orders/README.md) assess the preceding recipe's sensitivity to example order.

[Longer 8K training](tail/precision/batch/horizon/README.md) compares 36.864M targets with extra updates for the faster arms. At projected equal time the MXFP8 V/O forward recipe reached 0.61147 loss versus 0.61209 for MXFP8. It trailed by 0.00490 at equal data. [Explore both budgets](tail/precision/batch/horizon/index.html).

[4K versus 8K training](tail/precision/batch/README.md) found smaller single-update differences from BF16 but no clear reduction in the NVFP4 loss gap at equal data. Both batch sizes recovered about a third of the mean gap with MXFP8 V/O forward.

[What closes the NVFP4 training gap?](precision_gap.md) summarizes the matched controls, the most effective interventions and the mechanisms still in question.

[Selective MXFP8 forward](tail/precision/mixed/README.md) compares gate/up, V and O, and both changes with all hidden linear backward GEMMs in NVFP4. [Explore learning and complete update timing](tail/precision/mixed/index.html).

[Gate/up scale search](tail/precision/step_loss/gate/README.md) recovered 4.7% of the mean gap with an interval spanning zero and added 5–7% to layer forward time. Keep the ordinary 4/6 pack.

[Which steps improve held-out loss?](tail/precision/step_loss/README.md) compares 2,304 restored training updates across four seeds. [Explore the measurements](tail/precision/step_loss/index.html).

[Hybrid Muon cost and quality](tail/precision/head_hybrid/README.md). Applying 8+2 on all Muon matrices cost 19.8–20.3% per training step. Restricting it to QKV after the first block cost 1.3–1.8% with uncertain late gains. Keep five steps. [Compare training windows](tail/precision/head_hybrid/index.html).

[Head-wise QKV Muon](tail/precision/head_muon/README.md) reduced late loss in all eight paired runs with NVFP4 SiTU. The gain was 0.00460 with NVFP4 projections and 0.00592 with MXFP8 projections. [Explore the learning curves and update errors](tail/precision/head_muon/index.html).

[Forward and backward precision](tail/precision/directions/README.md). After aligning stochastic rounding, changing both projection passes to NVFP4 with NVFP4 SiTU increased late loss by 0.00228. Forward precision mattered most early. The late contributions varied across seeds. [Interactive results](tail/precision/directions/index.html).

[Separating QKV and O](tail/precision/split/README.md). With SiTU already in NVFP4, changing either projection group brought the complete update gain to about 4.1% versus full MXFP8. SiTU alone retained better mean late loss. [Interactive comparison](tail/precision/split/index.html).

[Which layers to quantize](tail/precision/cross/README.md). Keeping QKV and O in MXFP8 and changing SiTU to NVFP4 gained 3.13% in complete update rate on each 5090 and increased mean late loss by 0.00285. The reverse choice gained 1.62–1.70% and increased mean late loss by 0.00487. The reported precision covers both passes.

[Switching precision after warmup](tail/precision/warmup/README.md) recovered early learning but gave no lasting advantage over pure NVFP4 across four seeds. Keep one schedule for this recipe.

[Full precision comparison](tail/precision/README.md) · [Interactive training curves](tail/precision/index.html). On the revised 16-block Muon decoder, NVFP4 delivered 5.0–5.1% more complete updates per second than full MXFP8 on both HOME GPUs. Late held-out loss increased by 0.00706 across four seeds. The equal-time result depended on the stopping point.

[Last-block forward precision and residuals](tail/README.md) compares 72 short Muon runs. Upgrading only V, O and down in the final four blocks helped late loss on the 16-block prenorm decoder. The eight-block results differed. The [follow-up](tail/grid/README.md) found no persistent gain from adding a last-four upgrade to 4/6 at 12.288M targets. [Interaction dashboard](tail/grid/index.html). [Eight-block curves](tail/screen/index.html) · [Sixteen-block curves](tail/deeper/index.html)

[Hadamard × scale policy](projection_direct/hadamard_fit/README.md) tested single-product NVFP4 on the four-seed Muon recipe. RHT128 with stochastic EDEN reduced gain error but increased relative L2 error and missed ordinary 4/6 on late validation. Keep the original 4/6 control.

[Forward quantization corrections](projection_direct/forward_correction/README.md) improved D512 Muon validation loss on every seed when both activation and weight errors were corrected with two extra NVFP4 products. The late four-seed mean matched MXFP8 projections to within 0.00003 loss. The confidence bound still missed the original loss margin.

**Current priority is useful throughput at matched quality.** Follow the [agreed order of work](priorities.md) and [reuse measured schedules](training_tuning/README.md). Keep reporting all 30 workloads. A phase miss alone does not justify another kernel specialization.

[Grouped Muon](projection_direct/grouped_muon/README.md) improved D512 full-step replay throughput by 17.0–17.6% with five Newton–Schulz iterations and identical final training states. The implementation is opt-in for this benchmark.

[Direct H128 gradients with on-demand rounding](axis_tiles/README.md) clear 1.35× forward and backward for normalized E32 at 8K on both 5090s, including the zero-row stress test. This is a separate numerical policy from dynamic scaling. The 4K case remains short. Six short compiled training runs with the serial inline schedule saved 11–14 MiB at peak but ran 1–2% slower. [The full-step follow-up and 24-run study](axis_fit/README.md) restored the original random stream and optimizer state with grouped seeds. Nearest gradient scales reached 1.45–1.46× combined at 8K, with a weakest forward group of 1.345×. The public defaults remain unchanged.

[Saving the weighted SiTU activation in forward](down_save/README.md) and preparing both weight gradients directly improved combined E32 layer speed by 2.7–5.0% over the one-pass prototype. The 8K case reaches 1.40× forward and 1.30–1.33× backward versus full MXFP8. The extra forward work costs too much at 4K to retain the forward target.

[One-launch H128 preparation](one_pass/README.md) clears the forward target for normalized E32 at 4K and 8K on both HOME cards. Backward remains below 1.35×. The separate fixed-scale prototype improved short-run loss over dynamic NVFP4 on all six optimizer and seed pairs. The scorecard retains the original dynamic policy.

[Full Muon update replay](projection_direct/muon_replay/README.md) gave stochastic NVFP4 projections a 2.8% throughput advantage over replayed MXFP8 in the interleaved D512 test on each 5090. Both models used NVFP4 SiTU and BF16 attention. The optimizer consumed about 56% of replay time.

[Progress overview and all 30 workloads](overview.md)

[The 3,000-step Muon comparison](projection_direct/duration/README.md) reversed the [600-step projection result](projection_direct/scales.md). The original stochastic NVFP4 schedule finished at 0.83312 loss, the forward refit with nearest rounding at 0.83658, and MXFP8 at 0.82680. The faster isolated kernels gave no sustained throughput gain in ordinary compiled training. Keep the refit and nearest rounding in experiments.

[Direct projection backward](projection_direct/README.md) with overlapping gradient products brought coverage to 24/30. At 4K D512, GQA clears both targets on both GPUs. O still misses forward. All three 4K D512 shapes and 8K D768 O use the opt-in BF16-source policy in this speed scorecard. The other projections retain RHT16. Both 5090s cleared 4K QKV with 1.426–1.521× forward and 1.284–1.289× backward. In the earlier serial D512 decoder study with AdamW, full-step replay gained 7.1–7.3% against MXFP8 projections. Ordinary compiled training remained slower. Mean validation loss was close under AdamW and 0.0132 higher under Muon.

[H128 gate/up gradient preparation](expert_save/README.md) compared prepacking in forward with sharing the scale rounding launch in backward. The backward version gained 2.8–3.0% combined at E36. Matched MoE82 training showed little change in whole-model throughput.

[Direct BF16 preparation for projection backward](forward_save/README.md) improved combined QKV and O time by 6–11% versus the previous NVFP4 implementation. It changes the backward numerical policy. The 24-run follow-up is separate from the 30-shape scorecard.

Active on HOME, 2026-12-24. First measurements on two RTX 5090s, SM120, 170 SMs each, Torch 2.15.0+cu132 and CuTe DSL 4.9. All changes are experimental. No runtime default or published tuning cache changed.

[H128 backward cache hints](last_use/README.md) improved backward by 1.16–2.49% over the previous schedules on E32, E36 and E64. That study left 22 passing rows.

[Zero-safe MS-EDEN and corrected SiTU derivatives](paired_fma/README.md) improve E32 backward by 0.4–2.2% against the previous NVFP4 schedule on ordinary inputs. The new 8K backward reaches 1.221–1.244× MXFP8. The larger benefits on zero-rich synthetic inputs are separate diagnostics. Both E32 shapes remain open.

[Joint H128 weight packing and token scatter](joint_scatter/README.md) brings [coverage](coverage.csv) to **22/30**. E36 with 7,680 tokens and dynamic scales now clears all eight groups at 1.368–1.391× forward and 1.669–1.698× backward. Both 5090s showed faster forward medians on all four measured layers. The fresh GPU 0 searches selected the four measured schedules.

[Corrected SiTU and wider down stores](fma_panels/README.md) improved E36 and E64 forward in all 16 comparisons against prior NVFP4 on the two HOME cards. Dynamic E36 reaches 1.345–1.381× forward and 1.661–1.711× backward against MXFP8. GPU 0 missed three forward groups. Coverage stays at 21/30.

[Streaming the final BF16 weight load](retention/README.md) cut E128 forward DRAM reads by 14–15% on the two HOME cards. Forward improved by 4.25–4.44% over the previous NVFP4 path. Against MXFP8 the registered E128 layer reaches 1.116–1.129× forward and 1.924–1.976× backward. The [scorecard](coverage.csv) stays at 21/30.

[H128 block maxima](bank_scales/README.md) remove the second reduction launch. E32 at 8K gains 1.4–2.0% in forward over the previous dynamic implementation and E36 gains 1.0–1.7%. The registered schedules reach 1.333–1.345× MXFP8 forward and 1.659–1.690× backward at E36. Coverage remains 21/30.

[E36 QKV versus O](e36_split/README.md) · [Interactive curves](e36_split/index.html) · [Full-step profiles](e36_split/step.csv). Each projection contributes to the Muon gap. Both 5090s selected the same full-step plans after pairing the larger QKV weight-gradient tile with fused peaks. The selected NVFP4 stack gained 7.6% with Muon and 10.2% with AdamW over full MXFP8 in deterministic training. The schedule change itself made a much smaller difference.

[E36 precision attribution](e36_cross/README.md) · [Interactive curves](e36_cross/index.html) · [Projection timings](e36_cross/projections.csv). Across 36 runs, Muon lost 0.00939 from projections alone and 0.01012 from fixed SiTU alone. The joint gap was +0.01887. AdamW showed small favorable mean differences with uncertain bounds. At 7,680 tokens the tuned QKV and O schedules passed both phase targets on both 5090s. These supplemental rows leave the original 30-shape denominator unchanged.

[Registered E36 packer and training](e36/README.md) reached 1.389–1.402× forward and 1.671–1.727× backward on both HOME boards under explicit fixed scaling. All four cold tuning searches chose the measured schedule. Across 18 matched 600-step runs, switching the routed scale policy alone changed mean loss by less than 0.0006 in each optimizer. Equal quality remains unproven. Both NVFP4 arms show a larger loss gap with Muon at fixed data.

[Separate projection and SiTU training](factorial/README.md) · [Interactive validation curves](factorial/index.html) · [Full-step dispatch profiles](factorial/dispatch.md). All 48 runs finished at 3,000 steps. Each precision change contributes about half the persistent dense loss gap. MoE AdamW behaves differently. No intervention cleared both paired limits with three seeds. In a separate deterministic Dense32 AdamW check on both boards, whole-step CUDA Graph replay put the joint recipe 17.4–17.6% ahead of replayed MXFP8.

[Joint H128 weight packing with a fixed outer scale](constant_banks/README.md) reaches 1.386–1.392× forward and 1.666–1.708× backward at E36 with 7,680 tokens. The [600-step check](e36/README.md) leaves uncertainty about longer training. The registered dynamic-scale score stays at 21/30.

[16K projection stores](projection_stores/README.md) move [coverage](coverage.csv) to **21/30**. The 16K D768 O projection reaches 1.368–1.393× forward and 1.778–1.791× backward against MXFP8 on the two HOME cards. Reversing capture order also passed. Both joint-time searches tried the wider stores and selected other schedules.

[3,000-step follow-up](duration/README.md) · [Interactive curves](duration/index.html). All 24 runs finished. With SiTU and the projections switched together, the loss gap under Muon shrank by more than half on both models. NVFP4 still trailed in 10 of 12 matched pairs at equal tokens. MoE AdamW had the smallest gap and consistently gained at matched training time in the late window. None of the four cohorts passed the prespecified quality check.

[V-only Muon experiments](value/README.md) added 36 matched 600-step runs. Restoring both V operands to BF16 reduced native loss by 0.00274 in the three-seed screen. Correcting the input magnitude alone did not hold up on six fresh seeds. Native loss changed by −0.00010 and common BF16 accuracy by −0.040 percentage points. Keep the existing NVFP4 projection.

[H128 layout trials](layout_trials/README.md) tested reading both dY layouts directly, running the second weight pack alongside scatter and comparing pairs of BF16 magnitudes. E36 preparation looked 2.1 µs faster in isolation, but the full forward tied on both GPUs. Removing a dY temporary left peak memory unchanged. The runtime and scorecard retain the earlier schedules.

[Overlapping H128 weight scans and packing](overlap/README.md) improved E128 forward by 7.6–8.6% and E64 by 6.5–9.7% over the prior NVFP4 schedules. E36 reaches 1.327–1.333× MXFP8 forward and 1.649–1.709× backward. All five routed misses remain below target in forward. The eight-trial search picked the new schedule on all five shapes.

[Dense 64-row backward transposes](dense_tiles/README.md) bring the [scorecard](coverage.csv) to **20/30**. Both HOME boards clear every group at 4K D512 H1280, with 1.68–1.71× forward and 1.38–1.39× backward over full MXFP8. At 8K D768 H1536 backward reaches 1.50–1.51×. Both eight-trial searches selected the new layout. The D512 projection probe helped backward by 4–6% but still missed 1.20×.

[H128 profile after the gate and gradient changes](after_gate/README.md) puts 114 of 194 µs into E128 forward weight preparation. Wider scatter and store variants produced no consistent gain.

[Second pass with output panels, dense paired derivatives and joint dY packing](schedules.md). Three H128 expansions pass both speed gates with dynamic scales. The D768 dense case also clears both in two independent runs. The initial baseline tables below are preserved for comparison.

[Wider derivative loads and expert packing order](derivative.md) follow
the [joined dense packs](schedules.md#joined-dense-backward-packs).
Both HOME GPUs reach 1.47–1.48× backward for 8K D768 and 1.33–1.34×
for 4K D512. At 8K tokens, H128 E64 now reaches 1.55× forward and
1.98–1.99× backward. E128 still misses forward at 0.984× with grouped scale writes.

[H256 row-scaled output panels](row_panels.md) cleared both targets on both
5090s. At 15,360 and 30,720 tokens the tuner selected different gate kernels
and panel widths. Forward reached 1.43× and 1.73×, respectively, with
1.48–1.57× backward. Both formats screened eight schedules per shape.

[H128 gate comparisons](gate_exchange/README.md) show 7–8% higher forward
throughput than the previous ping-pong schedule at E32 and 4K tokens.
The new register gate and the existing TMA gate effectively tie in training.
The two 5090s reach
1.053–1.066× MXFP8 forward and 1.002–1.003× backward. The new option
works with the existing packed weights for training and frozen inference.
This gate change alone left coverage at 19/30.

[H128 incoming gradients](gradient_tiles/README.md) improved full backward
by 2.5–6.7% over the 64-slot X/Z schedules. The square-weight tuner selected
the new dY transpose on five of five shapes and direct scatter on four.
With BF16 layer boundaries, four of these five now clear 1.35× MXFP8
backward. All five still miss forward. The [standalone scorecard](coverage.csv)
keeps the FP32 combine.

[H128 weight-gradient tiles](partner_tiles/README.md) improved backward by
0.9–2.3% across the five remaining routed shapes. All 24 timing groups
favored the new tiles against the previous NVFP4 path. The registered
schedules still miss one or both MXFP8 gates. The eight-trial tuner can
choose the X and Z tiles independently.

[H128 preparation profiles](h128_refresh/README.md) cover all five routed misses.
Deferred weight transposition reduced forward time but slowed the combined
training pass on every shape. Frozen inference can omit the transpose entirely.
Preparing a routed H128 square-weight bank now uses 48–49% less peak memory.

[Exact weight maxima from AdamW and Muon](publish/README.md) give E128
a 1.07–1.14× forward speedup but save only 0.5–1.5% on the complete
expert update. E36 clears both gates with immediate AdamW reuse on both
boards. Immediate Muon reuse and the independent standalone layer miss
forward. Intervening cache pressure changes the ratios. The standalone
comparison excludes optimizer reuse.

[H128 weight reuse during gradient accumulation](step.md) clears both
targets in 4/8 cases at two and four microbatches. An additional 4K case
clears on the median only at four. With four microbatches, FP32 master
gradients and AdamW, NVFP4 expert updates gain 4.0–6.5% from reuse.
MXFP8 also benefits, especially at E128. The dynamic score below is unchanged.

[Fusing rounded weight maxima into the master cast](cast.md) saves 24.7 µs
per NVFP4 refresh at E128 and 1.3% on a four-microbatch expert update.
A faster MXFP8 cast keeps the forward ratio at 1.27×.

[Projection schedules, GQA shapes and training replays](projections.md).
Smaller dW tiles and joint backward packing bring D768 and D1024 O above
both speed targets on both HOME boards. See the separate extended cases
for the 4K, GQA and 16K limits.

[Sparse stabilization study](stabilization/README.md) · [Final curves and paired gaps](stabilization/index.html).
All 126 endpoints passed the audit. The six one-factor changes to the
81.9M routed stack produced no consistent reduction in the NVFP4 gap
across optimizers. The [five-model study](matrix/README.md) keeps RMSNorm,
QK normalization and no sink. It includes a 1.005B model with 98.7M active
parameters. [Interactive curves](matrix/index.html) · [Progress](matrix/status.csv) · [Completed comparisons](matrix/summary.csv).

The [90-run matrix](matrix/README.md#findings-at-step-600) is complete.
AdamW at 96.8M dense and 1.005B sparse met both learning margins. The
other four new comparisons missed them. Across all five models, every
Muon seed showed higher validation loss and lower accuracy with NVFP4. A [local gradient study](gradient_split/README.md)
replaces dX and dW independently while keeping the NVFP4 forward and
the original logical Muon matrices. On that laptop cohort, switching
precision in both orders attributed 63% of the native loss gap to forward.
In a [second 15-run study](forward_scope/README.md) on a 5090, QKV alone
recovered 54% of the change from switching all three forwards with NVFP4
derivatives and BF16 evaluation. Both diagnostics perform extra work and
are excluded from performance results.

[QKV quantization experiments](qkv_source/README.md) found that activations
and weights accounted for similar shares of the loss improvement when
restored to BF16. V had the clearest effect among the three output slices.
Testing six block scales reduced QKV output error by 6.6% but gave mixed
accuracy over six training seeds. The default stays at two scales.

The original training cohorts predate the panel implementation.
[Source audit instructions](qkv_source/README.md#reproduction) preserve
the old fingerprint for the matrix, forward and QKV studies.

[Grouped scale writes](scatter.md) are an option in the frozen and training
expert tuners. All twelve 5090 forward groups improved vs the previous
scatter, with 2.1–3.3% gains across three shapes. These improvements
leave the forward gate open. The 5090 counts below exclude laptop probes.

[Projection packing and RNG](projection_pack.md). A K256 schedule with
the fixed-scale BF16 pair decoder passed 16K D768 O in two independent
measurements on GPU 0. Both packers missed one forward group each on
GPU 1. Small D512 shapes still miss. Native generator settings
did not close both phase gaps. The [graph scope test](projection_pack.md#graph-scope)
shows how the gap changes across six calls in a single replay.

### Current measured coverage

The [81.9M sparse pilot](sparse/README.md) compares the four combinations
of MXFP8 and NVFP4 projections and experts with two optimizers and three
seeds. [Interactive learning curves](sparse/index.html) show where the
Muon deficit emerges. The study includes complete-update profiles and
a fix for repeated compilation across sparse SiTU layers.
The [Muon clipping follow-up](clipping/README.md) found worse loss
at 4 and without clipping for both precisions on every seed.

[24 of 30 training shapes](coverage.csv) pass both phase targets in all
four groups, including the designated repeats where available. Seventeen
shapes have a repeat in this table. The CSV identifies one study for
each shape and the matching rerun, keeping both phases together. Each
median gap in µs is max(0, NVFP4 median − MXFP8 median / target) for
the primary run. A zero median gap can still miss an individual group.
The dense table includes RHT16. Routed experts use dynamic weights.
Projections use the four-schedule comparisons or a follow-up with the
same MXFP8 winner. All measurements are for layers on matched inputs.

| Workload | Both targets | Remaining misses |
|---|---:|---|
| Dense SiTU | 7 / 8 | 2K D768 H256 |
| Routed SiTU | 6 / 10 | H128 at E32 4K and 8K, E64 4K and E128 8K |
| QKV | 3 / 3 | All pass |
| O projection | 2 / 3 | 4K D512 forward |
| Additional GQA QKV | 3 / 3 | D512 uses concurrent gradient products. D1024 passes with K128 only |
| Additional dense projections | 3 / 3 | All pass with the [16K forward store option](projection_stores/README.md) |

[Combined 32M learning study](stack/README.md) changes SiTU, QKV and O together. The [projection-only pilot](#learning-pilot) below keeps the MLP in BF16. The two experiments answer different questions. Small dynamic-weight inference remains separate from packing weights once.

## Goals and gates

These are the original measurement criteria. Keep the thresholds and denominators unchanged. Use the [current priorities](priorities.md) when deciding what to investigate or promote.

1. **SiTU-GLU** needs 1.35× MXFP8 in each direction for dense and routed experts. Use the [dense bands](../dense_situ_peaks/selected.json), the H128 and H256 expert cases below and six smaller forward-only workloads. MoE training starts at 4,096 local tokens before route expansion, with emphasis on 8,192 and above. Time shared experts separately and include routing, shared paths and optimizer in later model runs.
2. **QKV and output projections** need 1.35× forward and 1.20× backward individually, then stable learning with both enabled. Hold the attention core and optimizer constant. Screen MHA and add GQA projections, fixed and packed sequences, full blocks and whole models.
3. **Inference** needs an explicit `rtx.inference()` entry point for throughput tuning and packed-weight reuse. Measure conversion, first tuning, cache hit and warm inference for both formats. Verify lifecycle, model state, aliases, dtype and device changes, checkpoint reload and compiled reuse. Reuse the existing [packed layer contracts](../inference.md).
4. **Stabilization** needs matched BF16, MXFP8 and NVFP4 arms. Compare RMSNorm, TanhNorm, Derf and DyT at both prenorm sites. TanhNorm multiplies the affine gain and x by tanh(r)/r where r is per-token RMS, with the limiting ratio 1 at zero. Vary QK norm and sinks separately, then check interactions. Compare each precision gap within the same architecture to separate general improvements from NVFP4 stabilization. Record outliers, clipping, scale underflow, gradient and update direction and held-out quality.
5. **Convergence** needs both AdamW and Muon on eligible hidden matrices with AdamW elsewhere. Start with matched dense and sparse pilots, then multiple seeds for two dense models and three MoEs, including H128, H256 and the roughly 1B total / 100M active regime. Match initialization, masks, token order, validation, dropout, effective batch, optimizer semantics, LR schedule and token budgets. Give stochastic quantization its own reproducible draws. Track per-seed curves, fixed-token and fixed-time quality, memory, throughput and divergence. Set noninferiority margins from repeated control variability before evaluating each candidate.

Report the two directions separately. The [scorecard](scorecard.csv) gives group ranges, number of groups clearing each target and percentiles of block means. Timings below are screens. Repeat marginal winners independently and check model throughput, memory and learning before promotion.

## SiTU baseline

Each value is MXFP8 time divided by NVFP4 time. The two older controls in the [expert study](../situ_experts.md) and dense SiTU experiments use NVFP4 forward. Here both arms start with BF16 weights and activations. MXFP8 packs both projections and uses MXFP8 for all four backward products with saved BF16 gate and up. NVFP4 uses 4/6 selection, BF16 preactivations and stochastic MS-EDEN. Dense uses 1×16 scales and RHT128. Routed H128 shares square 16×16 weight tiles in both directions with RHT16 for the weight gradients. H256 uses row weights and RHT16. NVFP4 computes route gradients in hidden space. MXFP8 uses the saved expert output. The estimators differ, so speed and learning require separate checks.

| Tokens | D | Hidden | Dense forward | Dense backward | RHT16 backward |
|---:|---:|---:|---:|---:|---:|
| 2048 | 768 | 256 | 0.840 | 0.815 | 0.833 |
| 4096 | 512 | 1280 | 1.710 | 1.081 | 1.148 |
| 8192 | 768 | 1536 | 1.796 | 1.174 | 1.252 |
| 8192 | 1024 | 2560 | 2.031 | 1.454 | 1.548 |
| 4096 | 1536 | 3072 | 1.959 | 1.495 | — |
| 4096 | 2048 | 3072 | 1.957 | 1.630 | — |
| 4096 | 3072 | 3072 | 2.019 | 1.731 | — |
| 4096 | 4096 | 3072 | 2.112 | 1.858 | — |

| Tokens | Experts × capacity | k | D | Hidden | Forward | Backward | Fixed outer + scatter F | Fixed outer + scatter B |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 32×512 | 4 | 512 | 128 | 0.940 | 0.947 | 0.987 | 0.909 |
| 4096 | 64×512 | 8 | 1024 | 128 | 1.059 | 1.667 | 1.198 | 1.678 |
| 7680 | 36×1280 | 6 | 768 | 128 | 1.171 | 1.518 | 1.245 | 1.508 |
| 8192 | 32×1024 | 4 | 512 | 128 | 1.095 | 1.133 | 1.183 | 1.130 |
| 8192 | 64×1024 | 8 | 1024 | 128 | 1.184 | 1.940 | 1.249 | 1.930 |
| 8192 | 128×256 | 4 | 768 | 128 | 0.923 | 1.723 | 1.155 | 1.715 |
| 12288 | 36×2048 | 6 | 768 | 128 | 1.206 | 1.786 | 1.272 | 1.778 |
| 32768 | 32×4096 | 4 | 512 | 128 | 1.214 | 1.693 | 1.279 | 1.689 |
| 15360 | 60×1024 | 4 | 768 | 256 | 1.204 | 1.460 | — | — |
| 30720 | 60×2048 | 4 | 768 | 256 | 1.269 | 1.538 | — | — |

First-hit search compares direct scatter with gather on eligible full balanced H128 square-weight and H256 row-weight shapes. The schedule cannot change weight scaling.

The [small forward screen](infer.json) retains training layouts in inference mode, including backward weight packing in the square path. At E32, k4, D512 and 256/512/1024/2048 tokens, throughput was 0.693/0.815/0.770/1.064×. At E36, k6, D768 and 1536/3072 tokens, it was 0.953/1.217×. See the [independent frozen-weight comparison](frozen.md) for inference.

## What the profiles show

The [dense timeline](dense_nodes.json) and [expert timeline](moe_nodes.json) contain median kernel times and the first-to-last GPU span over 12 Nsight Systems graph replays per phase. Timing decisions use independent uninstrumented pairs.

- At dense D512 and D768 the fused derivative and rotation kernel takes 50.5 of 135.5 µs and 139.5 of 321.0 µs respectively. [Shorter rotations](rht16.json) helped both. They change the backward estimator.
- E128 spends 65.2 µs on maxima and 49.0 µs packing weights. A [fixed 2^-10 outer weight scale](fixed.json) drops the former to 11.0 µs, while packing grows to 70.2 µs. Local 4/6 scales remain dynamic. The /4 candidate saturates above 1.75 and /6 above 2.625. Keep this policy explicit.
- [Direct scatter plus fixed outer](combined.json) writes packed tokens directly into full balanced expert slots. Scatter alone preserves bytes and requires no additional precision change. Padded, constrained and incomplete assignments keep the gather path. Across the 8K D1024 k8 profile, down projection and output reduction together consume about 153 µs of 321 µs. See the [panel trace](panel_nodes.json) for the follow-up.
- At 4K D512, NVFP4 backward has 20 GPU nodes and a 95.4 µs span. MXFP8 has nine nodes and 83.7 µs. The NVFP4 hidden adjoint accounts for 20.6 µs and its two reuse packs for 15.7 µs. Removing input packing alone cannot close the gap.
- Across the 18 initial training shapes, minimum output or VJP cosine to FP32 was above 0.964 for NVFP4 and 0.997 for MXFP8. These are synthetic single draws at initialization. The [tests](../../tests/test_mxfp8_situ.py) separately check the quantized reference, compiled gradients and scatter bytes. No convergence conclusion follows.

## Method

[Dense](dense.json), [H128](moe.json), [H256](h256.json). Screen three plans per arm on combined forward and backward latency, then remeasure selected plans. These are bounded schedule screens based on prior NVFP4 schedules and new MXFP8 controls. Expand the MXFP8 search before making release claims. All routed times include dispatch of packed inputs, both projections, activation, combine and route gradients on fixed shuffled assignments. Router computation, shared experts, norms, optimizer and compilation are outside the graph timings.

A is MXFP8 and B is NVFP4. Alternate ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four seconds between groups. Each observation averages 12 consecutive graph pairs with fresh forward and stochastic draws. The small inference study uses 32 replays per observation and two candidate schedules per arm. Compute the median B/A ratio across groups using within-group medians, then invert. Percentiles in the CSV describe 16 block averages per arm. They are descriptive at this sample size.

Run from the repo root with one available GPU visible per process. Use a fresh directory for results.

```bash
out=$(mktemp -d)
python -m benchmarks.compare_situ_mx dense "$out/dense.json"
python -m benchmarks.compare_situ_mx moe "$out/moe.json" --indices 3 5 0 1 2 4 6 7
python -m benchmarks.compare_situ_mx moe "$out/h256.json" --indices 8 9
python -m benchmarks.compare_situ_mx_forward "$out/infer.json"
python -m benchmarks.profile_situ_mx "$out/dense.json" "$out/rht16.json" 1 2 0 3
python -m benchmarks.profile_situ_mx "$out/moe.json" "$out/fixed.json" 3 5 0 2
python -m benchmarks.profile_situ_mx "$out/moe.json" "$out/combined.json" 3 5 0 2 1 4 6 7 --scatter
nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$out/moetrace" python -m benchmarks.profile_situ_mx "$out/moe.json" "$out/moetrace.json" 3 5 0 2 --trace
python -m benchmarks.report_situ_mx "$out/moetrace.sqlite" "$out/moe_nodes.json"
python -m benchmarks.score_nvfp4_goal "$out"
```

## Attention projection screen

Use BF16 input and master weights in both arms. Quantization, two full gradients, random draws and partner preparation are timed. [Separate packs](proj.json) and [joint current-max packing](projjoint.json) follow the same numerical policy. [Fixed outer scales](projfixed.json) give X a factor of 1/128 and W a factor of 1/1024. This removes the reductions and permits a single joint pack launch. Each 16-element block still selects its own FP4 grid. For X the /4 and /6 candidates can saturate above 14 and 21. For W those thresholds are 1.75 and 2.625. Probe clipping on trained models before adopting the policy. Both backward products use RHT16 with MS-EDEN scale rounding and 4/6 requantization of decoded saved operands.

These are projections in isolation with MHA dimensions, using the normal MXFP8 implementation with autotuning off and the K256 NVFP4 schedule where possible. Repeat with equal expanded search budgets before qualification. A [second GPU confirmation](projconfirm.json) repeats the initial candidate wins.

| Tokens | D | Projection | Separate F / B | Joint F / B | Fixed F / B | Fixed repeat F / B |
|---:|---:|---|---|---|---|---|
| 4096 | 512 | QKV | 0.947 / 0.916 | 1.117 / 0.886 | 1.442 / 0.900 | — |
| 4096 | 512 | O | 0.559 / 0.870 | 0.647 / 0.788 | 0.979 / 0.870 | — |
| 8192 | 768 | QKV | 1.158 / 1.225 | 1.207 / 1.209 | 1.608 / 1.216 | 1.649 / 1.222 |
| 8192 | 768 | O | 1.001 / 1.101 | 1.189 / 1.079 | 1.582 / 1.105 | — |
| 8192 | 1024 | QKV | 1.305 / 1.385 | 1.328 / 1.373 | 1.719 / 1.384 | 1.715 / 1.404 |
| 8192 | 1024 | O | 1.153 / 1.199 | 1.303 / 1.180 | 1.711 / 1.203 | 1.662 / 1.175 |

## Learning pilot

[Matched pairs](pilot/matched.csv) and [training logs](pilot/) cover a six-layer, 32,067,840-parameter causal TinyStories byte model. Each run uses 600 updates of 16 × 512 targets, 4,915,200 targets in total. Evaluation uses the same disjoint final 131,072 targets. Native evaluation retains the training projection format. Common evaluation temporarily reads the same weights with BF16 linears. The comparison checks initial weight and data digests and identical step-zero BF16 evaluation. The SiTU MLP, causal BF16 SDPA, RoPE, post-sublayer RMSNorm, embeddings and vocabulary head are fixed. Only QKV and O change precision together. Gradient clipping is global at 1.0 with FP32 optimizer masters and a constant 3e-4 learning rate.

For AdamW seeds 711–713 the native loss and accuracy were 1.04108 and 68.295% for BF16, 1.03724 and 68.516% for MXFP8, 1.04236 and 68.346% for fixed NVFP4. NVFP4 trailed MXFP8 on all three seeds. Reading both with BF16 reduced the average loss gap from 0.00512 to 0.00339. Peak steady PyTorch allocations were 1.94, 2.04 and 1.86 GiB respectively. Runs used separate boards, so the training throughput logs are descriptive. The study covers initial learning, without an equivalence claim.

### Muon and AdamW

The Muon pilot uses the same data and seeds. Torch Muon updates separate FP32 views of Q, K, V, output, gate, up and down. The other parameters stay on AdamW. Muon uses Nesterov momentum 0.95, five Newton–Schulz steps and the match_rms_adamw learning-rate adjustment. Every run clipped gradients on all 600 steps. The NVFP4 deficit persisted with common BF16 readout. This is one clipping and learning-rate recipe.

| Optimizer | BF16 loss / accuracy | MXFP8 loss / accuracy | NVFP4 loss / accuracy | NVFP4 minus MXFP8 loss |
|---|---|---|---|---:|
| AdamW | 1.04108 / 68.295% | 1.03724 / 68.516% | 1.04236 / 68.346% | +0.00512 |
| Muon and AdamW | 0.91281 / 72.146% | 0.91472 / 72.066% | 0.92642 / 71.745% | +0.01171 |

### Stabilization screen

Only the two prenorm modules per block change for the activation rows. All retain channel gain. TanhNorm uses the requested RMS formula. [Chen et al., equations 3 and 10](https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_Stronger_Normalization-Free_Transformers_CVPR_2026_paper.pdf) define DyT and Derf. Here both have a learned scalar slope initialized at 0.5 and learned channel bias. Derf has a learned scalar shift initialized to zero. The QK and sink rows start from the RMS baseline. The sink adds one zero key/value with constant zero logit visible to all queries. Padding Q as well and discarding the extra output preserves causal indexing. A CPU test compares the result and all gradients against explicit logits.

Three matched seeds per cell. Negative loss gaps favor NVFP4. Accuracy gaps use percentage points. The last column counts the seeds on which NVFP4 beat MXFP8 in validation loss. The RMS row uses the same runs reported above.

| AdamW variant | BF16 | MXFP8 | NVFP4 | Loss gap | Accuracy gap, pp | Lower NVFP4 loss |
|---|---:|---:|---:|---:|---:|---:|
| RMSNorm | 1.04108 | 1.03724 | 1.04236 | +0.00512 | -0.170 | 0/3 |
| Gain only | 1.02241 | 1.02435 | 1.02727 | +0.00292 | +0.012 | 1/3 |
| TanhNorm | 1.04193 | 1.03802 | 1.03801 | -0.00001 | +0.058 | 2/3 |
| DyT | 1.01789 | 1.01318 | 1.01581 | +0.00263 | -0.114 | 1/3 |
| Derf | 1.01286 | 1.01194 | 1.01749 | +0.00555 | -0.196 | 1/3 |
| Disable QK norm | 1.05155 | 1.04845 | 1.04802 | -0.00043 | +0.023 | 2/3 |
| Add sink | 1.03708 | 1.03777 | 1.03935 | +0.00158 | +0.022 | 2/3 |

DyT gave the lowest NVFP4 loss in this pilot. TanhNorm nearly closed the mean precision gap, with per-seed differences from −0.00333 to +0.00559. Removing QK normalization also closed the gap while raising loss for both formats. Derf improved absolute loss in both. A zero-logit sink reduced the mean gap. No interaction or longer-horizon benefit is established. These 72 runs cover a single model family and the projections only. The stabilization variants still need the Muon controls, training with the SiTU kernels, and sparse models.

```bash
python -m benchmarks.compare_eden_projection "$out/proj.json" --indices 0 1 2 3 4 5
python -m benchmarks.compare_eden_projection "$out/projjoint.json" --indices 0 1 4 5 2 3 --packing joint
python -m benchmarks.compare_eden_projection "$out/projfixed.json" --indices 0 1 4 5 2 3 --packing fixed
python -m benchmarks.compare_eden_projection "$out/projconfirm.json" --indices 5 0 4 --packing fixed
for arm in bf16 mx fixed; do
    python -m benchmarks.train_eden_projection "$out/pilot" "$arm"
    python -m benchmarks.train_eden_projection "$out/pilot" "$arm" --muon
done
for arm in bf16 mx fixed; do
    for norm in affine tanhnorm dyt derf; do
        python -m benchmarks.train_eden_projection "$out/pilot" "$arm" --prenorm "$norm"
    done
    python -m benchmarks.train_eden_projection "$out/pilot" "$arm" --no-qk
    python -m benchmarks.train_eden_projection "$out/pilot" "$arm" --sink
done
python -m benchmarks.report_eden_training "$out/pilot"
python -m benchmarks.score_nvfp4_goal "$out"
```

## Packed inference

[Complete trained MoE prefill](trained_inference/transfer/prefill/README.md) achieved 1.091–1.147× at 512 tokens and 1.121–1.130× at 8,192 against prepacked MXFP8. The 128-token follow-up improved both formats by 1.74–1.78× using segmented quota repair. With matching repair the median NVFP4 advantage was only 2.3–3.5%.

[Trained decoder prefill](trained_inference/README.md) covers four D512 checkpoints, fullgraph replay, cache reload and offline projection calibration on two HOME GPUs. With frozen NVFP4 SiTU, calibrated NVFP4 projections achieved 1.099–1.174× the throughput of packed MXFP8 projections. Full MXFP8 projections retained better mean validation loss.

[Snapshot batching and fresh-process reuse](inference_reuse.md) on the
RTX 5060 Laptop. Both formats skipped search and matched the original
outputs on two inputs. First calls still included kernel setup.

[Prepacked H128 and H256 SiTU MoE](frozen.md). Two of six H128 and all
four H256 fixed-route shapes exceed 1.35× over prepacked MXFP8. The
four H256 results span 1.402–1.928×. Across four full H128
modules, packing reduces persistent storage by about 71.5% and speeds up
NVFP4 inference by 6.2–7.2% relative to dynamic NVFP4.

[Prepacked training projections and dense SiTU](eden_inference.md) reuse
the experimental training scales. Against two extensively tuned MXFP8
schedules, 512-row QKV ran at 1.336–1.338× on GPU 1. The four-trial MXFP8
comparison overstated the gain. Packing dense SiTU once produced
1.24–1.72× vs dynamic NVFP4.

[Experimental API](../inference.md#experimental-inference-snapshots) and [paired timings](inference.json) on one 512 × 768 → 2304 QKV projection. Each dynamic and packed arm received extensive tuning in a fresh directory. Results compare packed weights to dynamic weights **within each format**. Input quantization is included. This is a different implementation from the experimental training projection.

| Format | Dynamic µs | Packed µs | Speedup | Dynamic bytes | Packed bytes | Pack setup | Packed first call |
|---|---:|---:|---:|---:|---:|---:|---:|
| MXFP8 | 10.24 | 8.25 | 1.242× | 3,538,944 | 1,824,800 | 419 ms | 23.08 s |
| NVFP4 | 41.29 | 24.59 | 1.680× | 3,538,956 | 995,376 | 96 ms | 16.10 s |

MXFP8 gave the shortest latency here. NVFP4 reduced storage the most. Relative L2 to FP32 for packed MXFP8 and NVFP4 was 0.0376 and 0.1391 respectively. This is one cold setup and warm graph replay study, including first-use overhead in each setup number. Reproduce with `python -m benchmarks.profile_inference_session "$out/inference.json" "$out/fresh-cache"`.

## Next iterations

1. With [streaming BF16 loads](retention/README.md), E128 still needs 30.0 µs less forward time on GPU 0. The remaining reduction took 1.25 µs on GPU 1. Target weight traffic and saved layouts. After [joint scatter](joint_scatter/README.md), E64 at 4K needs another 10.06 µs. At E32 4K, 7.1 µs forward and 21.8 µs backward remain. The [direct dY probe](layout_trials/README.md) saved at most 1.5% in full backward. Target the activation derivative and partner layouts next.
2. The remaining dense miss is 2K D768 H256. Target 7.7 µs in forward and 9.8 µs in backward. The [new transpose](dense_tiles/README.md) alone leaves the joint time near parity.
3. Close the 4K D512 O forward gap. [Direct operand packing and concurrent gradients](projection_direct/README.md) brought both QKV and GQA above both targets.
4. The [crossed study](factorial/README.md) isolates comparable dense losses from SiTU and projection precision. Separate QKV from O under dense Muon, with MXFP8 SiTU. The [E36 split](e36_split/README.md) found similar losses despite the large O gradient. Quantify how much precision sensitivity remains after longer training before prioritizing one projection.

All figures here use the experimental checkout based on a54288e with local changes. The scorecard includes slow cases. No hardware saturation exception is applied.
