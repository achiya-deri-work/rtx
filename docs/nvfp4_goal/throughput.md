# NVFP4 throughput on HOME • 25 December 2026

[Fused E32 input-gradient scaling](directional/writeback/transfer/finish/backward/gate/floor/README.md) saved one launch and improved backward in 32/32 groups over the previous NVFP4 schedule. Backward reached 1.408–1.434× full MXFP8 at 8K and 1.160–1.182× at 4K. Complete isolated AdamW updates improved by 0.46–0.62% on average.

[E32 gate scheduling and packing](directional/writeback/transfer/finish/backward/gate/README.md) cleared 1.35× full MXFP8 separately for forward and backward in all 24 groups at 8K. At 4K backward reached 1.139–1.140×. With the same gate schedule and balanced graph construction order, each AdamW writer beat fresh NVFP4 in 44 of 48 complete update groups. These are isolated routed layers.

[Grouped optimizer weight preparation](directional/writeback/banks/README.md) improved 32K E128 training over fresh NVFP4 packing by 1.62% with AdamW and 1.51% with Muon. Both packed paths matched exactly. The [earlier E32 comparison](directional/writeback/banks/e32/README.md) used the previous backward schedule.

[Library routing and step overhead](price_layout/library/README.md) reproduced the E128 32K comparison at 1.3345× AdamW and 1.3040× Muon including validation and logging. Seven of eight groups cleared 1.30×. The weakest Muon group reached 1.29965×. Validation accounts for 99.3% of the extra wall time. The flat autotuner now has a fused pricing candidate. The full trainer still uses experimental graph rewrites.

[Expert-major routing](price_layout/README.md) improved E128 NVFP4 update throughput at 32K by 2.51% with AdamW and 2.35% with Muon. Applying the same layout to MXFP8 yielded 1.359× and 1.326× for training, or 1.335× and 1.304× including validation and logging. All eight wall groups passed 1.30× on seed 711. The weakest was 1.30021×. This supersedes the paired training timings below. The new layout remains experimental and fixed-token learning results are unchanged.

[Symmetric dense Muon](published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/projection_rng/finish64/live/paired/shared_dx/output/matched/muon/README.md) improved NVFP4 training by 1.41% at 32K on E128. Giving both formats this solver yielded 1.318× for training and 1.29664× including validation every 100 steps and logging. All four training groups cleared 1.30× and all four wall groups missed. This supersedes the earlier Muon timings below. AdamW is unchanged.

[Matched E128 reductions and logging](published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/projection_rng/finish64/live/paired/shared_dx/output/matched/README.md) improved the MXFP8 control by 1.67–1.68%. With both paths fused, NVFP4 reached 1.350× for AdamW and 1.315× for Muon during training. Including MXFP8 validation every 100 updates and local logging, the ratios were 1.326× and 1.294×. The earlier 1.347× and 1.312× wall ratios below used the original MXFP8 reduction.

[Fusing routed SiTU, the shared expert and the residual](published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/projection_rng/finish64/live/paired/shared_dx/output/README.md) saved 0.25–0.28 ms in forward per E128 update at 32K. Including validation and logging, NVFP4 reached 1.347× MXFP8 with AdamW and 1.312× with Muon. All eight groups cleared 1.30×. The pass matches the observed Torch 2.15 Inductor rounding order and stays experimental.

[Direct seed reuse in projections and SiTU](published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/projection_rng/README.md) lifted complete 32K E128 training to **1.313× MXFP8 with Muon and 1.345× with AdamW** over three seeds per optimizer. All eight interleaved groups and 173/174 sustained windows cleared 1.30×. The implementation preserved all 23,368 overlapping NVFP4 training triplets. Fixed-token quality is unchanged. The pass is specific to the measured Torch 2.15 Inductor graphs and remains experimental.

The [corrected E128 comparison](published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/neighbors/README.md) across three seeds per optimizer reached 1.294× with Muon and 1.322× with AdamW for ordinary NVFP4 at 32K. Both optimizers beat MXFP8 on loss and accuracy at every late matched GPU-time reading. At fixed tokens Muon missed the endpoint margins. Neighboring QKV and O scales closed 20.7% of the late native loss gap for AdamW and 2.7% for Muon. The change missed the common BF16 matched-time criterion on both. Retain ordinary 4/6.

The [E128 32K training comparison](published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/learning/README.md) found lower loss and higher accuracy with NVFP4 at all 30 late matched-time readings. The fixed-token endpoint passed the AdamW margins and missed both Muon margins. A [paired QKV schedule comparison](published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/README.md) with corrected Muon norm reductions reached 1.288× at 32K and 1.312× at 64K. The 32K gap is 0.292 ms per update at fixed MXFP8 time.

**E64 reaches 1.353× at 32K. Before changing the QKV schedule, E128 reached [1.286× at 32K and 1.313× at 64K](published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/README.md) with grouped Muon, the BF16 router projection and a tiled SiTU backward pass.** Both dense widths reach 1.30× on selected large batches. The smaller MoE pools reach 1.10–1.11× at 4K–8K with the same optimized Muon in both formats. The deterministic comparisons use BF16 attention. The separate RTX MXFP8 attention test uses that core in both arms. NVFP4 and MXFP8 cover the attention projections and SiTU linears in both directions. These measurements use explicit experimental schedules on RTX 5090.

The [E128 follow-up](published_grid/model/batch/dx/banks/scale/profile/README.md) measured 1.310× for forward plus backward at 32K. At 64K it reached 1,031,079 targets/s and 1.223× per complete update. All eight isolated directions passed at both sizes.

The [64-channel expert scratch schedule](published_grid/model/batch/dx/half/README.md) brought E128 to 1,059,274 targets/s at 64K. It also improved E64 at 32K. Both have 262,144 assignments. At 131,072 assignments, E128 32K retained its previous schedule.

[Sharing the SiTU output gradient](published_grid/model/batch/dx/share_dy/README.md) improved both formats. E128 now reaches 1,009,174 NVFP4 targets/s at 32K and 1,078,735 at 64K. Forward plus backward reaches 1.336× and 1.318×. Adding the optimizer brings both below the complete-update target.

[E128 router projection and gradient tiling](published_grid/model/batch/dx/rotary_tiles/README.md) found no meaningful whole-step improvement from packing more token tiles. Switching the router latent projection to BF16 inputs with FP32 output in both arms improved NVFP4 throughput to 1,044,016 and 1,113,824 targets/s. This changes training arithmetic. The single-seed validation loss at 524 steps rose by 0.00024 and 0.00066 for NVFP4. Keep the FP32 controls for exact comparisons.

## Component targets

**The large pools pass the isolated component targets. Short routed banks and some complete updates still miss.** The rows below use the best qualified schedules for each comparison. The D512 expert measurement uses fixed assignments and dynamic scaling. The two larger models use routed weight maxima produced by the optimizer. A component pass here applies to forward and backward separately.

| Local tokens | D512 QKV, O and dense SiTU | D512 E32 H128 routed | E64 and E128 H128 decoders |
|---|---|---|---|
| 8,192 | 3/3 | Miss in both directions | E128 routed forward misses even with published maxima |
| 16,384 | 3/3 | Pass | 8/8 across both models |
| 32,768 | 3/3 | Pass | 8/8 across both models |

The [larger model comparison](published_grid/model/batch/README.md) counts QKV, O, shared SiTU and routed SiTU per model. The isolated O follow-up used a different schedule from the complete update. Full training also includes routing, attention, residuals, clipping and the optimizer. In the [32K Muon learning runs](published_grid/model/batch/dx/learning/runtime.csv), sequential throughput ratios across the three seeds were 1.309–1.314× for E64 and 1.227–1.236× for E128. These agree with the interleaved pass and miss below. The [learning results](published_grid/model/batch/dx/learning/README.md) separate quality at equal tokens from quality at equal GPU time.

A pass requires every interleaved timing group to meet the target in each direction. The [original 30-shape scorecard](overview.md) has 7/8 dense SiTU, 6/10 routed SiTU and 11/12 attention projection passes. At 8,192 tokens and above, 16/18 pass. Keep that record intact. Follow-ups below use additional schedules, newer model code or different assumptions about available inputs.

The following D512 measurements give **forward / backward** speed relative to genuine MXFP8. The expert bank is a separate measurement with fixed assignments. The full dense decoder contains no routed experts.

| Component | Required | 8K | 16K | 32K |
|---|---:|---:|---:|---:|
| QKV including prenorm | 1.35 / 1.20 | 1.631 / 1.297 | 1.574 / 1.552 | 1.393 / 1.472 |
| Output projection | 1.35 / 1.20 | 1.485 / 2.051 | 1.553 / 2.448 | 1.703 / 2.364 |
| Dense SiTU H1280 including prenorm | 1.35 / 1.35 | 1.850 / 1.353 | 1.995 / 1.370 | 1.908 / 1.394 |
| E32 top-4 H128, dynamic scales | 1.35 / 1.35 | **1.259 / 1.238 miss** | 1.469 / 1.770 | 1.819 / 1.756 |

The [layer report](tail/precision/batch/speed/thorough/directions.md) includes the 16K and 32K expert panels. The [32K QKV schedule](tail/precision/batch/speed/thorough/update/stripes/README.md) replicated on both boards. [Dense 8K backward](tail/precision/batch/speed/thorough/adjoint/README.md) passed by just 0.0004× in its weakest repeat group. The [normalized E32 variant](axis_tiles/README.md) at 8K reached 1.385–1.400× forward and 1.390–1.406× backward on ordinary inputs. Its fixed scaling assumptions limit transfer.

## H128 experts and complete updates

With [optimizer-supplied weight maxima](published_grid/README.md), E64 D1024 top-8 at 4K reaches 1.370–1.385× forward and 1.853–1.911× backward on immediate reuse. Intervening memory traffic drops forward to 1.349× in the AdamW diagnostic. E128 D768 top-4 at 8K reaches 1.285–1.290× forward and 1.999–2.053× backward on immediate reuse. Its forward misses every group.

| Complete training update | NVFP4 / MXFP8 | 1.30× |
|---|---:|---|
| [D512 Muon 8K](tail/precision/batch/speed/thorough/update/README.md) | 1.216× | Miss |
| [D512 Muon 16K and 32K](tail/precision/batch/speed/thorough/update/README.md) | 1.308× and 1.325× | Pass |
| [D1024 Muon 16K](tail/precision/batch/speed/README.md) | 1.275–1.276× | Miss |
| [D1024 AdamW 16K](tail/precision/batch/speed/thorough/README.md) | 1.374–1.378× | Pass |
| [D1024 Muon 32K](tail/precision/batch/speed/thorough/README.md) | 1.316–1.324× | Pass |
| [124M E64 AdamW 4K](published_grid/model/README.md) | 1.115× | Miss |
| [124M E64 Muon 4K](published_grid/model/front/README.md) | 1.112× | Miss |
| [166M E128 Muon 8K](published_grid/model/front/README.md) | 1.103× | Miss |
| [124M E64 Muon 16K and 32K](published_grid/model/batch/README.md) | 1.210× and 1.212× | Miss |
| [166M E128 Muon 16K and 32K](published_grid/model/batch/README.md) | 1.128× and 1.142× | Miss |
| [124M E64 Muon 32K, paired QK and direct dQKV](published_grid/model/batch/attention/README.md) | 1.260× | Miss |
| [166M E128 Muon 32K, paired QK and direct dQKV](published_grid/model/batch/attention/README.md) | 1.184× | Miss |
| [124M E64 Muon 32K, aligned head](published_grid/model/batch/prenorm/README.md) | 1.265× | Miss |
| [166M E128 Muon 32K, aligned head](published_grid/model/batch/prenorm/README.md) | 1.192× | Miss |
| [124M E64 Muon 32K, dX panels, graph cast and striped dY](published_grid/model/batch/dx/README.md) | 1.306× | Pass |
| [166M E128 Muon 32K, dX panels, graph cast and striped dY](published_grid/model/batch/dx/README.md) | 1.221× | Miss |
| [166M E128 Muon 32K, shared input packing and tuned O](published_grid/model/batch/dx/banks/README.md) | 1.231× | Miss |
| [166M E128 Muon 64K, wide assignment and striped Sinkhorn](published_grid/model/batch/dx/banks/scale/README.md) | 1.211× | Miss |
| [124M E64 Muon 32K, 64-channel scratch](published_grid/model/batch/dx/half/README.md) | 1.353× | Pass |
| [166M E128 Muon 32K, fused early repair](published_grid/model/batch/dx/banks/scale/profile/README.md) | 1.240× | Miss |
| [166M E128 Muon 64K, 64-channel scratch](published_grid/model/batch/dx/half/README.md) | 1.256× | Miss |
| [166M E128 Muon 32K, shared output gradient](published_grid/model/batch/dx/share_dy/README.md) | 1.260× | Miss |
| [166M E128 Muon 64K, shared output gradient](published_grid/model/batch/dx/share_dy/README.md) | 1.272× | Miss |
| [166M E128 Muon 32K, BF16 router projection](published_grid/model/batch/dx/rotary_tiles/README.md) | 1.271× | Miss |
| [166M E128 Muon 64K, BF16 router projection](published_grid/model/batch/dx/rotary_tiles/README.md) | 1.286× | Miss |
| [166M E128 Muon 32K, grouped dense optimizer](published_grid/model/batch/dx/rotary_tiles/dense_muon/README.md) | 1.277× | Miss |
| [166M E128 Muon 64K, grouped dense optimizer](published_grid/model/batch/dx/rotary_tiles/dense_muon/README.md) | 1.292× | Miss |
| [331M E128 Muon 32K, eight decoder blocks](published_grid/model/batch/dx/banks/scale/README.md) | 1.247× | Miss |

On the [instrumented E128 schedule](published_grid/model/batch/dx/banks/README.md#direct-measurement-of-gaps), replay alone reached 1.23103× and the wall timer including metric readback reached 1.23098×. The median within-block gap was 7.84 µs per update for both models. Clipping and optimizer work cost about 7.7 ms in each format. Printing, validation and checkpoint writes were outside these timers.

The later [BF16 projection comparison](published_grid/model/batch/dx/rotary_tiles/learning/README.md) isolates the router change in NVFP4 training. At 32K the faster projection bought 84–88 additional Muon updates or 97–101 additional AdamW updates by the control's 3,000-step GPU budget. Keep FP32 routing available for matched-data runs.

The [expert input-gradient follow-up](published_grid/model/batch/dx/README.md) reduced E64 from 46.67 to 45.20 ms and E128 from 35.69 to 34.83 ms. At 724,948 and 940,804 targets/s these runs reproduced all aligned-head training observations and validation checks. All eight E64 timing groups across two processes reached 1.303–1.309×. With shared input preparation and the tuned output schedule, E128 took 34.57 ms against 42.55 ms for MXFP8. It still needs to save 1.84 ms at that MXFP8 time. The dynamic expert autotuner now compares both channel orders on eligible large pools.

The [aligned-head and prenorm follow-up](published_grid/model/batch/prenorm/README.md) reached 702,121 and 918,100 targets/s. Relative to the paired QK runs this saved about 1.3 ms on both models in both formats. The remaining gaps are 1.27 and 2.98 ms with these MXFP8 times fixed. Regenerating QKV columns from residuals and saved inverse RMS cuts peak NVFP4 allocation by another 256 and 221 MiB at less than 0.6% throughput cost. The separate FFN residual adjoint did not help.

At 32K the paired QK and gradient packing changes bring forward plus backward to 1.302× and 1.238×. Before aligning the output head the remaining costs were 1.48 ms on E64 and 3.30 ms on E128. Packing preserved all 524 training observations per model against the paired QK control. The QK change itself shifts rounding and the training trajectory. With the same determinism setting, a tuned RTX MXFP8 attention core and BF16 SDPA were within 0.3% on the complete step at sequence length 512.

At [16K and 32K on the two H128 decoders](published_grid/model/batch/README.md), all 16 isolated QKV, O, shared and routed comparisons passed both directions after the panel and O schedule follow-ups. The complete training runs include the router and panel changes. They retain the original O schedule. E128 at 32K reached 781,456 targets/s, 40.5% faster than the previous NVFP4 run and 14.2% faster than matched MXFP8.

The later [32K D512 QKV schedule](tail/precision/batch/speed/thorough/update/stripes/README.md) measured 1.329× for the whole step in a separate process. Both formats took slightly longer in absolute terms. The [longer D512 runs](tail/precision/batch/speed/thorough/update/learning/README.md) measured 1.300× and 1.320× with Muon, 1.356× and 1.353× with AdamW at 16K and 32K. The Muon 16K result is borderline.

The [fused QK Muon timings](published_grid/model/front/tuned_costs.csv) give 13.65 → 12.29 ms on E64 and 17.58 → 15.95 ms on E128. Keeping MXFP8 p50 fixed, NVFP4 needs to save about **1.80 ms and 2.43 ms** respectively to reach 1.30×. Forward plus backward alone reached 1.222× and 1.197× in separate phase measurements. The [phase checks](published_grid/model/front/README.md#component-qualification) passed QKV on both shapes and O and shared SiTU on E128. E64 O backward and shared SiTU missed. E128 routed forward remains open.

The [follow-up preserving the original trajectory](published_grid/model/front/README.md#preserving-the-original-training-trajectory) reached 1.104× on E64 and 1.103× on E128 with the original QK implementation. Even before clipping and the optimizer, the two speedups were 1.202× and 1.183×.

The [earlier three-seed learning study](published_grid/model/learning/README.md) predates the embedding, QK and schedule changes. Across 2,900 timed steps per arm per seed, E64 reached 1.083× with Muon and 1.117× with AdamW. E128 reached 1.074× with Muon and 1.100× with AdamW. The latter used the same optimized router and was measured in sequential runs only.

[Packed inference](frozen.md) also has its own measurements. For example, E32 D512 at 256–1,024 tokens stays near parity with packed MXFP8 and reaches 1.441× at 2,048. The training results give no guarantee for small inference requests.
