# NVFP4 progress on HOME, 26 December 2026

**Qualification complete for bidirectional encoders.** See the [final checklist](checklist.md) for measured passes, accepted exceptions, startup cost and fixed-token loss.

[**Tuned training across three encoders**](tuned_encoders/README.md) cleared 1.25× over MXFP8 in all 72 wall-time and GPU timing groups. All 18 comparisons favored NVFP4 on validation loss and error at equal time. At equal data the loss was higher in 15 comparisons. These trials repeat the same seeds as the earlier studies. [Interactive scorecard](tuned_encoders/index.html)

**All 96 [active training groups](bidi_active.csv) cleared 1.25× over MXFP8.** E32 is deferred. The [331M eight-block E128](masked_e128/depth8/README.md) reached 1.372× with AdamW and 1.353× with Muon plus AdamW. At equal training time, mean validation error fell by 0.968 and 0.739 percentage points respectively. At equal data, Muon error rose by 0.243 points.

[Opt-in split-K for H512 dW](situ_sparsity/split_dw/README.md) accelerated backward by 6–15% in six compiled layer comparisons. E32 at 32K improved by 1.27% with AdamW and 0.43% with Muon plus AdamW. Reordered reductions changed the training histories.

**Training scope.** The [three accepted exceptions](checklist.md#accepted-performance-exceptions) are dense D768 H256 at 2K, routed E32 D512 H128 at 4K and single-call D512 O forward at 4K. E32 full-update work is deferred.

[Exact E32 optimizations](masked_e32/stack/README.md) improved 8K NVFP4 throughput by 5.7% with AdamW and 15.1% with Muon on seed 741. Updated MXFP8 controls put whole-step speed at 1.147× and 1.103×. At 32K the same E32 model reached 1.184× and 1.173× with schedules transferred from 8K. [E128 with fresh directional packing](masked_e128/packing/README.md) still reached 1.318× and 1.314×. Token count and optimizer packing explain only part of the difference.

[Bidirectional E128 at 32K](masked_e128/README.md) reached 1.346× AdamW and 1.325× Muon plus AdamW over MXFP8 in complete updates. All six NVFP4 trajectories led at the same training time. At equal data, the mean loss gaps were +0.00092 and +0.00778. [Interactive results](masked_e128/index.html)

[Bidirectional E32 at 8K](masked_e32/isolation/README.md) reached 1.123× and 1.095×. Switching QKV and O alone raised loss on all six comparisons. The shared and routed SiTU switch raised it on five. Keep the full-update and standalone component targets separate.

[Tuning projection phases separately](projection_direct/transfer/retention/README.md) chose BF16 saves at 4K D512 O and QKV on both 5090s. At 8K D768 O, packing columns during forward saved more in backward and improved compiled joint throughput by 2.0–2.3%. [Cooperative dX](projection_direct/transfer/README.md) remains independently selectable.

[Registered E32 backward](quant_prep/e32_decoder/registered/README.md) improved isolated SiTU backward by 9.2–11.6% over generic NVFP4. Six-block AdamW steps improved by 0.49–0.77% across the two cards with exact agreement through 524 updates. 8K backward clears the MXFP8 target. The 4K E32 miss is an accepted exception.

[Trained E128 prefill with shared packed inputs](quant_prep/inline_gate/prefill/README.md) reached 1.089–1.133× packed MXFP8 and 1.017–1.046× previous NVFP4 on rotating inputs. All NVFP4 validation logits matched. Sharing added 0.32–1.42% over independent inline preparation at 512–1,024 tokens and was flat to slightly negative at 128. Both inference options remain opt-in.

[Direct peak reduction](quant_prep/e32_peaks/README.md) and the [restored E32 backward schedule](quant_prep/e32_profile/README.md) reached 1.324–1.341× forward and 1.398–1.439× backward against full MXFP8 at 8K with current optimizer summaries. F+B improved 1.0–1.4% over the previous NVFP4 preparation at fixed backward. The AdamW-inclusive change reversed with construction and measurement order. The direct reduction is available in the experimental tuner. The specialized backward remains a compiled study.

[Splitting down-weight packing with current optimizer summaries](quant_prep/published/README.md) cleared both phase targets on E36 and E64. On E128 after 256 MiB intervening traffic it improved forward by 3.5–4.8% over serial packing, reaching 1.281–1.304× MXFP8. Direct reuse was mixed. Keep the search optional.

[Dependent launch for D512 O](projection_direct/handoff/README.md) improved compiled forward plus backward by 3.6–3.7% over the wide-store Direct control. Against MXFP8, forward reached 1.238–1.259× and backward reached 1.400–1.471×. Forward remains below target.

[H128 training by weight preparation](pair_peak/README.md) separates fresh packing from optimizer-prepared operands. With prepared weights, E64 at 4K and E128 at 8K cleared both 1.35× targets. E32 at 4K still misses backward.

[Live E32 training](directional/writeback/selection/decoder/README.md) tests the six-way selection on a 49M decoder with AdamW at 4K and 8K. [Learning curves](directional/writeback/selection/decoder/index.html) · [E128 optimizer selection](directional/writeback/selection/README.md)

[Fused E32 input-gradient scaling](directional/writeback/transfer/finish/backward/gate/floor/README.md) saved one launch and improved backward in 32/32 groups over the previous NVFP4 schedule. Backward reached 1.408–1.434× full MXFP8 at 8K and 1.160–1.182× at 4K. Complete isolated AdamW updates improved by 0.46–0.62% on average.

[Current priorities](priorities.md) focus on reusable kernels and complete training updates with fixed optimizer recipes. The original per-phase scorecard below remains a regression check.

[Direct H128 gradients with on-demand rounding](axis_tiles/README.md) clear 1.35× forward and backward for normalized E32 at 8K on both 5090s, including the zero-row stress test. This is a separate numerical policy from dynamic scaling. The 4K case remains short. Six short compiled training runs with the serial inline schedule saved 11–14 MiB at peak but ran 1–2% slower. [The full-step follow-up and 24-run study](axis_fit/README.md) restored the original random stream and optimizer state with grouped seeds. Nearest gradient scales reached 1.45–1.46× combined at 8K, with a weakest forward group of 1.345×. The public defaults remain unchanged.

[Saving the weighted SiTU activation in forward](down_save/README.md) and preparing both weight gradients directly improved combined E32 layer speed by 2.7–5.0% over the one-pass prototype. The 8K case reaches 1.40× forward and 1.30–1.33× backward versus full MXFP8. The extra forward work costs too much at 4K to retain the forward target.

[One-launch H128 preparation](one_pass/README.md) clears the forward target for normalized E32 at 4K and 8K on both HOME cards. Backward remains below 1.35×. The separate fixed-scale prototype improved short-run loss over dynamic NVFP4 on all six optimizer and seed pairs. The scorecard retains the original dynamic policy.

[Full Muon update replay](projection_direct/muon_replay/README.md) gave stochastic NVFP4 projections a 2.8% throughput advantage over replayed MXFP8 in the interleaved D512 test on each 5090. Both models used NVFP4 SiTU and BF16 attention. The optimizer consumed about 56% of replay time.

**24 of 30 training shapes pass both speed goals.** At 8,192 local tokens or more, 16 of 18 pass. The two exceptions are H128 routed banks with 32 and 128 experts. The best evidence for spending a fixed training time on NVFP4 comes from the 82M MoE with AdamW. MXFP8 remains the safer choice for fixed-token quality under Muon.

[Study index](README.md) · [Coverage and shortfalls](coverage.csv) · [Timing distributions](scorecard.csv) · [Inference API](../inference.md)

## Reading the results

The two HOME RTX 5090s used Torch 2.15.0+cu132 and CuTe DSL 4.9. Results describe the experimental working tree based on a54288e. This is a dated snapshot. The separate learning studies identify the source versions they ran. They predate some later schedule changes.

Each ratio divides full MXFP8 time by NVFP4 time for one direction. Both start with BF16 operands and pay for packing. SiTU includes both projections in forward and all four products in backward. Routed layers take fixed assignments and include combine and route gradients. Model timings also pay for routing, shared experts and the optimizer. The attention comparison changes the QKV and O linear layers. The attention core stays BF16 in the learning studies.

SiTU requires 1.35× per direction. Projections require 1.35× forward and 1.20× backward. Each selected schedule must clear every timing group and designated repeat. Four interleaved groups use ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps. Seventeen rows have a designated repeat. First-use tuning is outside steady timing. The geometric means weight each shape once using its primary median. They do not predict model throughput.

| Family | Forward passes | Backward passes | Both | Geomean F | Geomean B |
|---|---:|---:|---:|---:|---:|
| Dense SiTU | 7/8 | 7/8 | 7/8 | 1.742× | 1.506× |
| Routed SiTU | 6/10 | 8/10 | 6/10 | 1.401× | 1.595× |
| Attention projections | 11/12 | 12/12 | 11/12 | 1.505× | 1.379× |

[Equal active width](situ_sparsity/README.md) compares dense H512, E32 and E128 at 32K without changing the component scorecard.

## All 30 training workloads

D is model width, H is SiTU hidden width, E counts experts and k counts routes per token. Tokens are local before routing. The table uses the primary measurement. For misses, the last column gives the median microseconds to save in forward and backward respectively. Clearing that median alone still leaves the four-group requirement.

| Layer | Tokens | Shape | Forward | Backward | Both or remaining µs F / B |
|---|---:|---|---:|---:|---:|
| dense | 2,048 | D768 H256 | 0.853× | 1.057× | 7.66 / 9.81 |
| dense | 4,096 | D512 H1280 | 1.682× | 1.376× | Pass |
| dense | 4,096 | D1536 H3072 | 1.959× | 1.495× | Pass |
| dense | 4,096 | D2048 H3072 | 1.957× | 1.630× | Pass |
| dense | 4,096 | D3072 H3072 | 2.019× | 1.731× | Pass |
| dense | 4,096 | D4096 H3072 | 2.112× | 1.858× | Pass |
| dense | 8,192 | D768 H1536 | 1.799× | 1.501× | Pass |
| dense | 8,192 | D1024 H2560 | 2.013× | 1.548× | Pass |
| routed | 4,096 | E32 k4 D512 H128 | 1.151× | 1.005× | 6.91 / 22.05 |
| routed | 8,192 | E32 k4 D512 H128 | 1.263× | 1.232× | 4.83 / 12.83 |
| routed | 32,768 | E32 k4 D512 H128 | 1.684× | 1.745× | Pass |
| routed | 7,680 | E36 k6 D768 H128 | 1.374× | 1.673× | Pass |
| routed | 12,288 | E36 k6 D768 H128 | 1.584× | 1.820× | Pass |
| routed | 15,360 | E60 k4 D768 H256 | 1.434× | 1.479× | Pass |
| routed | 30,720 | E60 k4 D768 H256 | 1.731× | 1.547× | Pass |
| routed | 4,096 | E64 k8 D1024 H128 | 1.269× | 1.851× | 8.90 / 0.00 |
| routed | 8,192 | E64 k8 D1024 H128 | 1.553× | 1.990× | Pass |
| routed | 8,192 | E128 k4 D768 H128 | 1.116× | 1.924× | 30.00 / 0.00 |
| O | 4,096 | 512 → 512 | 1.259× | 1.400× | 0.58 / 0.00 |
| GQA | 4,096 | 512 → 768 | 1.447× | 1.282× | Pass |
| QKV | 4,096 | 512 → 1536 | 1.521× | 1.289× | Pass |
| O | 8,192 | 512 → 512 | 1.454× | 1.614× | Pass |
| QKV | 8,192 | 512 → 1536 | 1.469× | 1.281× | Pass |
| O | 8,192 | 768 → 768 | 1.657× | 1.529× | Pass |
| GQA | 8,192 | 768 → 1152 | 1.516× | 1.261× | Pass |
| QKV | 8,192 | 768 → 2304 | 1.530× | 1.247× | Pass |
| O | 8,192 | 1024 → 1024 | 1.670× | 1.350× | Pass |
| GQA | 8,192 | 1024 → 1536 | 1.473× | 1.217× | Pass |
| QKV | 8,192 | 1024 → 3072 | 1.730× | 1.412× | Pass |
| O | 16,384 | 768 → 768 | 1.393× | 1.778× | Pass |

## What moved performance

[The 3,000-step Muon comparison](projection_direct/duration/README.md) reversed the [600-step projection result](projection_direct/scales.md). The original stochastic NVFP4 schedule finished at 0.83312 loss, the forward refit with nearest rounding at 0.83658, and MXFP8 at 0.82680. The faster isolated kernels gave no sustained throughput gain in ordinary compiled training. Keep the refit and nearest rounding in experiments.

[Direct projection backward](projection_direct/README.md) with overlapping gradient products brought coverage to 24/30. At 4K D512, GQA clears both targets on both GPUs. O still misses forward. All three 4K D512 shapes and 8K D768 O use the opt-in BF16-source policy in this speed scorecard. The other projections retain RHT16. Both 5090s cleared 4K QKV with 1.426–1.521× forward and 1.284–1.289× backward. In the earlier serial D512 decoder study with AdamW, full-step replay gained 7.1–7.3% against MXFP8 projections. Ordinary compiled training remained slower. Mean validation loss was close under AdamW and 0.0132 higher under Muon.

[H128 gate/up gradient preparation](expert_save/README.md) compared prepacking in forward with sharing the scale rounding launch in backward. The backward version gained 2.8–3.0% combined at E36. Matched MoE82 training showed little change in whole-model throughput.

[Direct BF16 preparation for projection backward](forward_save/README.md) improved combined QKV and O time by 6–11% versus the previous NVFP4 implementation. It changes the backward numerical policy. The 24-run follow-up is separate from the 30-shape scorecard.

- **Dense SiTU.** Fused activation and 4/6 quantization, saved BF16 gate/up, Hadamard rotation, stochastic MS-EDEN backward, joined operand packing, wider derivative loads and [64-row transposes](dense_tiles/README.md). At 4K D512 H1280 backward moved from 1.081× to 1.376×. Narrow H256 at 2K remains slower than MXFP8 forward.
- **Routed SiTU.** H128 reuses square 16×16 weight scales in both orientations. H256 uses row scales. The tuner can vary scatter, gate implementation, panel widths, gradient tiles, and the order and overlap of weight scans. [Block maxima](bank_scales/README.md) eliminate a second reduction launch. [Streaming the final BF16 load](retention/README.md) reduced E128 DRAM reads by 14–15% and improved forward by 4.25–4.44% versus the prior NVFP4 implementation. Preparing weights for few assignments per expert remains expensive.
- **E32 at 4K and 8K.** [Corrected paired derivatives](paired_fma/README.md) won 15 of 16 backward timing groups against the previous NVFP4 schedule. They save 0.4–2.2% on ordinary inputs. Zero-rich synthetic controls gained more and are excluded from the scorecard.
- **E36 at 7,680 tokens.** With [fixed outer scaling](e36/README.md), both GPUs cleared both thresholds at 1.389–1.402× forward and 1.671–1.727× backward. The 600-step loss change versus dynamic scaling was under 0.0006 in each optimizer mean. This stays a separate numerical policy. With [corrected FP32 arithmetic and wider stores](fma_panels/README.md) and [joint weight packing and input scatter](joint_scatter/README.md), dynamic scaling cleared all eight groups. The latest measurements reach 1.374–1.385× forward and 1.673–1.733× backward.
- **H128 backward.** [Last-use cache hints](last_use/README.md) and corrected derivatives improved all 24 backward groups against the previous schedules on E32, E36 and E64. At a BF16 output and gradient boundary, E32 at 8,192 tokens reached 1.409–1.455× backward but still fell short in forward. The table retains the original FP32 boundary.
- **Attention projections.** Joint packing, smaller weight-gradient tiles, fused peak reductions and [wider output stores](projection_stores/README.md) extended coverage. [Fresh-process tuning](e36_split/README.md#first-hit-deployment) reloaded four successful choices with zero new evaluations. The remaining projection miss is 4K D512 O forward.
- **Full updates.** [E36](e36_split/README.md) with fixed SiTU and selected projections gained 7.6% with Muon and 10.2% with AdamW, including the optimizer. The [Dense32 AdamW replay experiment](factorial/dispatch.md) gained 17.4–17.6% on the two cards. In the projection-only comparison launch overhead reversed the ranking between ordinary dispatch and graph replay.
- **Inference.** The experimental `rtx.inference()` takes independent prepacked snapshots and tunes for warm throughput. [Fresh-process checks](inference_reuse.md) verified cache hits, compilation and replay on different inputs. [Fixed-route inference](frozen.md) passed 1.35× on 2/6 H128 and 4/4 H256 shapes against prepacked MXFP8. H128 at 256–1,024 tokens was near parity. The full H128 modules gained 6.2–7.2% and used about 71.5% less persistent storage versus dynamic NVFP4. This excludes the source model and temporary allocations.

## Inference and reuse

The [inference session](../inference.md#experimental-inference-snapshots) creates an independent eval copy. Rebuild it after changing the source weights. Prepare and tune it before compilation or graph capture. The default extensive search allows up to 64 trials with a soft 180-second budget per context. A cache hit skips search and can still require kernel initialization.

The implementation matters for projections. At 512 rows, D768 QKV, the [generic packed linear](README.md#packed-inference) took 24.59 µs in NVFP4 and 8.25 µs in MXFP8. The [specialized training projection](eden_inference.md) with fixed outer scales reached 1.336–1.338× over two extensively tuned packed MXFP8 schedules on the second card. A shorter search overstated its advantage. For dense SiTU, prepacking reached 1.24–1.72× versus dynamic NVFP4, with no matched packed MXFP8 comparison in that test.

| [Fixed-route SiTU](frozen.md) | Local tokens | NVFP4 vs packed MXFP8 | Shapes passing all groups |
|---|---:|---:|---:|
| E32 H128 | 256–1,024 | 0.993–1.004× | 0/3 |
| E32 H128 | 2,048 | 1.441× | 1/1 |
| E36 H128 | 1,536–3,072 | 1.334–1.469× | 1/2 |
| E60 H256 | 1,920–7,680 | 1.423–1.550× | 2/2 |
| E100 H256 | 3,200–12,800 | 1.402–1.928× | 2/2 |

Both sides prepack weights. H256 uses 45.5% less persistent expert storage than packed MXFP8. The separate whole-module H128 comparison includes routing and a shared expert. Its baseline is dynamic NVFP4. Tiny H128 capacities pad to 128, and activation preparation consumes much of the GEMM savings. Evaluation on random inputs establishes performance and numerical differences only. The [trained D512 decoder](trained_inference/README.md) now covers dense inference. [Quality transfer](trained_inference/transfer/README.md) covers larger dense and routed checkpoints. [Complete trained MoE prefill](trained_inference/transfer/prefill/README.md) reached 1.12–1.13× packed MXFP8 at 8,192 tokens. At 128 tokens changing the quota algorithm helped both formats far more than switching precision. Incremental decoding remains open.

## What the training runs established

The [90-run matrix](matrix/index.html) covers two dense models and three MoEs up to 1.005B total and 98.7M active, three precisions, two optimizers and three seeds. At 600 steps all 15 Muon seed pairs had higher loss and lower accuracy under NVFP4. Muon still gave the lowest absolute average loss for every model. AdamW on the 96.8M dense and 1.005B sparse models cleared both short-run learning margins. Some controls are reused across studies.

### Five models at 600 steps

Loss differences are NVFP4 minus MXFP8 in held-out nats per byte. Positive values favor MXFP8. Speed compares measured training time at equal work. Muon applies to each logical projection and expert matrix separately, with AdamW on embeddings, routing and norms. See the [model specifications and controls](matrix/README.md).

| Model, total / active M | AdamW speed | AdamW loss difference | Muon speed | Muon loss difference |
|---|---:|---:|---:|---:|
| Dense 32.07 / 32.07 | 1.082× | +0.01031 | 1.131× | +0.02358 |
| Dense 96.77 / 96.77 | 1.303× | −0.00305 | 1.154× | +0.02055 |
| MoE 81.92 / 32.38 | 1.119× | +0.00078 | 1.065× | +0.01704 |
| MoE 307.36 / 43.12 | 1.040× | +0.00777 | 1.023× | +0.01543 |
| MoE 1,004.67 / 98.70 | 1.065× | −0.00053 | 1.037× | +0.01218 |

### Two models at 3,000 steps

The [48-run follow-up](factorial/index.html) includes the [24 joint and control runs](duration/index.html). Each run saw 24.576M ordered TinyStories byte targets over 3,000 updates. Each row averages three matched seeds. The last column interpolates equal training time over five late checkpoints. It is a sensitivity check.

| Model | Optimizer | Loss MX → NV | Accuracy MX → NV | Training speed | Peak GiB MX → NV | Late equal-time loss difference |
|---|---|---:|---:|---:|---:|---:|
| Dense 32M | AdamW | 0.75427 → 0.76750 | 76.627 → 76.259% | 1.038× | 2.218 → 2.084 | +0.00547 |
| Dense 32M | Muon | 0.68545 → 0.69630 | 78.575 → 78.233% | 1.117× | 2.089 → 1.956 | +0.00006 |
| MoE 82M | AdamW | 0.73813 → 0.73955 | 77.062 → 77.015% | 1.088× | 3.690 → 3.246 | −0.01044 |
| MoE 82M | Muon | 0.66830 → 0.67477 | 78.952 → 78.835% | 1.063× | 3.384 → 2.943 | −0.00010 |

All 48 runs finished with finite metrics. At equal tokens, the joint recipe trailed in 10 of 12 pairs. None of the four cohorts established noninferiority on both loss and accuracy under the prespecified paired limits. The long comparison covers two small models and a single dataset. Global routing couples positions and limits conclusions about autoregressive decoding.

[Separate layer interventions](factorial/README.md) implicated both projections and SiTU. [E36](e36_split/index.html) also showed separate penalties from QKV and O under Muon. The [gradient split](gradient_split/README.md) attributed about 63% of the native loss gap to forward on one laptop cohort. [Additional scale candidates](qkv_source/README.md) improved isolated error without a reliable training benefit. The [126-run stabilization study](stabilization/index.html) found no consistent precision-specific improvement across optimizers from TanhNorm, Derf, DyT, gain only, removing QK norm or adding a fixed zero sink. Retain RMSNorm and QK norm without a sink as the control.

### Which changes account for the gap?

In the 3,000-step study, changing only the projections raised dense Muon loss by 0.00577. Changing only SiTU raised it by 0.00500. Both together raised it by 0.01085. On the 82M MoE with AdamW, the corresponding changes were −0.00024, +0.00477 and +0.00142. The effect depends on the model and optimizer.

In a [separate 600-step E36 experiment](e36_split/README.md) with MXFP8 SiTU, switching just QKV cost 0.00624 loss under Muon and switching just O cost 0.00519. Both together cost 0.00939. Under AdamW the joint change was −0.00073. In the [gradient experiment](gradient_split/README.md), using BF16 derivatives throughout the affected layers recovered 34% of the dense Muon gap. Restoring only dX recovered 23% and only dW recovered 17%. Those effects overlap.

### Per-head Muon on the 16-block D512 decoder

[Per-head QKV updates](tail/precision/head_muon/README.md) improved both controls. The [4K forward comparison](tail/precision/mixed/README.md) found a 5.0–5.2% full-update speedup for NVFP4 over MXFP8. MXFP8 V/O forward retained about 4.2% and recovered 30.9% of the mean loss penalty. [Doubling the batch](tail/precision/batch/README.md) at equal data with fixed peak LR left a +0.00948 mean penalty for NVFP4, against +0.00739 at 4K. At 8K, full NVFP4 gained 8.3% in update throughput and MXFP8 V/O forward retained 7.3%. Both reached 0.80 loss sooner on all four seeds. At 0.78, full NVFP4 lost on all four and mixed precision won two. These runs share the BF16 attention core. They measure hidden-layer precision.

The [36.864M-target extension](tail/precision/batch/horizon/README.md) measured the actual extra updates afforded by the paired steady rates. At equal data the pure and mixed recipes trailed by 0.00601 and 0.00490 loss. At projected equal time the corresponding differences were +0.00052 and −0.00062. Common BF16 evaluation favored both at equal time. Results depend on the checkpoint. [Inspect all four seeds](tail/precision/batch/horizon/index.html).

## Remaining work

The [cost of the remaining misses](priorities.md) suggests prioritizing improvements that affect full updates across models. Keep the six misses visible and validate new policies at fixed tokens and fixed time before broadening the defaults.
