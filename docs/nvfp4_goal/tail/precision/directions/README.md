# How much of the projection gap comes from each pass?

[Interactive results](index.html) · [Protocol and reproduction](protocol.md) · [Seed scores](seeds.csv) · [Endpoint checks](summary.csv) · [Paired effects](effects.csv) · [Window means](means.csv)

**Projection forward precision matters most early.** In the last five evaluations the forward and backward effects were too close relative to seed variation to rank confidently. Keep the current precision choices experimental. No timing claim follows from these runs.

## Four paired training seeds

All rows below use NVFP4 SiTU in both passes. They vary QKV and O together in all 16 blocks of a D512 decoder. Training uses causal BF16 SDPA, RMS prenorm, QK norm, FP32 RoPE, BF16 residuals and five-step Muon. Each seed sees 12.288M byte targets. Scores average steps 2,600 through 3,000 on 65,536 held-out targets. We reserve the same projection rounding draws for both backward choices, so the SiTU computations get the same random stream.

| Projection forward | Projection backward | Run | Native loss | Native accuracy | Common BF16 loss |
|---|---|---|---:|---:|---:|
| MXFP8 | MXFP8 | sync_mx | 0.775973 | 76.029% | 0.774261 |
| NVFP4 | MXFP8 | sync_fwd | 0.777393 | 75.955% | 0.774337 |
| MXFP8 | NVFP4 | nv_bwd | 0.777006 | 75.997% | 0.775130 |
| NVFP4 | NVFP4 | pre | 0.778255 | 75.982% | 0.774820 |

Each contribution averages the effect of changing one pass with the other pass held first at MXFP8 and then at NVFP4. Positive values mean higher loss with NVFP4. The standard deviations are across the four paired seeds.

| Five evaluations ending at | Forward contribution ± SD | Backward contribution ± SD | Combined |
|---|---:|---:|---:|
| 500 | +0.024548 ± 0.003713 | +0.006356 ± 0.002877 | +0.030904 |
| 1,500 | +0.003753 ± 0.002938 | +0.002982 ± 0.000604 | +0.006735 |
| 3,000 | +0.001334 ± 0.000998 | +0.000947 ± 0.001759 | +0.002282 |
| 3,000, common BF16 | −0.000117 ± 0.001095 | +0.000676 ± 0.001639 | +0.000559 |

With native randomness the projection gap was +0.004210. Reserving the unused draws changed the MXFP8 projection control by +0.001928 with the same arithmetic. The [per-seed stream changes](random_stream.csv) are comparable to the late effects. Earlier component percentages describe their particular runs. The aligned experiment controls the stream *within NVFP4 SiTU* and cannot reassign the full MXFP8 versus NVFP4 gap. Neither mixed direction cleared both frozen endpoint limits against full MXFP8.

## Attention and projection errors on trained weights

On the two aligned MXFP8-backward training recipes, changing just the attention core to packed RTX MXFP8 increased late loss by 0.000164–0.000428 across the four combinations of training recipe and evaluation projection. On the same weights, changing MXFP8 projections to NVFP4 with BF16 attention cost 0.001307–0.002038. These are paired forward evaluations of models trained with BF16 attention. They leave MXFP8 attention backward and adaptation during training untested. See [means](attention.csv) and [individual seeds](attention_seeds.csv).

With fixed BF16 activations and incoming derivatives we compared NVFP4 dW to BF16 at the end of training. Values below average the two training recipes. The four-gradient column sums the four microbatch products in FP32 before comparison. It measures cancellation on these samples, without changing the optimizer batch.

| Projection | Relative RMS error at 4,096 targets | After summing four gradients |
|---|---:|---:|
| Q | 11.05% | 9.83% |
| K | 11.32% | 9.77% |
| V | 6.66% | 5.06% |
| O | 10.41% | 8.33% |

QKV dX error was 11.63% and O dX error was 11.48%. These [local measurements](gradients.csv) precede clipping, momentum and orthogonalization. They do not establish the noise in a Muon update. See also [per-seed gradients](gradient_seeds.csv).

## Does the final O backward explain the last branch's higher RMS?

We changed only the last block's O projection dX and dW to MXFP8. Every forward projection stayed NVFP4. We preserved the rounding draws and reused the four seeds that first revealed the discrepancy. This is an exploratory test.

| MXFP8 projection backward coverage | Final attention branch RMS | Late loss | Common BF16 loss |
|---|---:|---:|---:|
| None | 0.11693 | 0.778255 | 0.774820 |
| Last O only | 0.08771 | 0.780485 | 0.777470 |
| All QKV and O | 0.08555 | 0.777393 | 0.774337 |

Last O alone closed 93.1% of the gap in pre-add branch RMS. Earlier attention branches changed by just +0.00009 on average. Late native loss increased by 0.002230 on average and worsened on three seeds. Native accuracy fell on all four seeds, by 0.087 percentage points on average. Common BF16 loss worsened on all four seeds. Keep the full NVFP4 control and avoid selecting an optimizer by how closely its branch magnitudes match MXFP8.

[Effects](last_o/effects.csv) · [Paired changes](last_o/changes.csv) · [Variation across seeds](last_o/limits.csv) · [Per-block RMS](last_o/layers.csv) · [Training windows](last_o/means.csv) · [Endpoint bounds](last_o/bounds.csv) · [Proposed head-wise Muon study](muon.md)
