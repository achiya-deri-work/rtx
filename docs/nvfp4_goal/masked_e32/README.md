# E32 balanced masked-byte training

[Preserving V and O inputs in blocks 1–2](activation_dw/README.md) tests the effect of individual operands on the actual optimizer and on learning. [Interactive comparison](activation_dw/index.html)

[Selective NVFP4 gradient packing](selective_dy/README.md) separates incoming gradient errors from the weight and activation operands on identical states. Changing QK and O dX improved six of six native validation pairs. [Interactive comparison](selective_dy/index.html)

[Attention projection gradients](projections/README.md) covers the early V spikes, the Muon update discrepancy and the validation effects of O and QKV backward. [Interactive comparison](projections/index.html)

[V versus QK and O weight gradients](v_weight/README.md) isolates their effects individually and together, with [training comparisons](v_weight/index.html) and a [solver replay](v_weight/solver.html).

[When backward precision matters](periods/README.md) compares early and continuing precision changes, traces the five Muon iterations and separates V spikes from sustained loss differences. [Interactive comparison](periods/index.html)

[E32 backward precision](gradients/README.md) separates the routed experts, shared expert, selected routing scores and attention projections. The weight-gradient change with the largest single-step effect increased validation loss on all six comparisons.

[Per-sample optimized updates](stack/README.md) include the larger E32 pools and the grouped D512 optimizer.

[Precision isolation](isolation/README.md) compares QKV and O against shared and routed SiTU at fixed QK RMSNorm. The MXFP8 controls repeated all 1,500 updates and validation scores exactly.

[Profile and complete update tests](profile/README.md) cover the original batch-wide routing. To reproduce these historical runs, use `--sinkhorn-scope batch`. New E32 masked-byte runs default to per-sample Sinkhorn with batch-wide QB and repair.

The [per-sample study](per_sample/README.md) repeated all 12 trajectories with independent Sinkhorn reductions per sequence. QB and repair still share one batch. NVFP4 loss improved in all six matched runs, with little change in throughput.

[Fixed-QK normalization and sink results](stabilization/README.md) · [Trained inference, tuning and short-input routing](inference/README.md)

## Original batch-wide Sinkhorn

All 12 trajectories finished 1,500 updates. At equal data, NVFP4 had higher final native loss on each of six pairs. Most of the average loss gap persisted when rereading both models in MXFP8. These results cover bidirectional masked prediction on TinyStories. They do not qualify causal routing.

| Optimizer | Mean final loss MX → NV | Mean accuracy MX → NV | Loss gap under common MX readout | Median k input tokens/s MX → NV | Paired speed | Setup peak MiB MX → NV |
|---|---:|---:|---:|---:|---:|---:|
| AdamW | 0.53549 → 0.55345 | 83.95 → 83.51% | +0.01610 | 772 → 865 | 1.122× | 2081 → 1741 |
| Muon | 0.49857 → 0.51211 | 84.97 → 84.69% | +0.00966 | 608 → 662 | 1.085× | 1834 → 1502 |

The paired standard deviation of the final native loss gap was 0.00321 for AdamW and 0.00634 for Muon. These are three seeds per optimizer. This study has no equivalence threshold and no matched-time comparison. Common readout measures the effect of changing the forward precision of the trained model. It cannot identify the source of any gap in the learned weights.

[Protocol](protocol.md) · [All metrics by checkpoint](scores.csv) · [Final and late seed means](summary.csv) · [Timing groups, tails, gradient norms and memory](updates.csv) · [AdamW 741](mlm741adamw0.json) · [742](mlm742adamw0.json) · [743](mlm743adamw0.json) · [Muon 741](mlm741muon1.json) · [742](mlm742muon1.json) · [743](mlm743muon1.json)

## Subsequent shared SiTU test

The decoder results above used the original shared H512 schedules. A separate screen tried 16 backward configurations on fresh activations. It crossed 64×64, 64×128 and standard weight-gradient tiles with K-loop choices and two additional joint preparation layouts. It required exact agreement to select a schedule and 1.5% lower median graph time. Independent compiled comparisons held forward fixed. All outputs, three gradients and RNG advancement matched the previous NVFP4 schedule exactly for seeds 711–713. Both cards chose two 64×64 weight-gradient tiles. The 4K choice kept 64×32×128 preparation and 8K selected 64×64×256.

| Tokens | NV backward gain vs prior | NV joint gain vs prior | F / B / joint vs MXFP8 |
|---|---:|---:|---:|
| [4K](jointdw0.json) | 1.148× | 1.104× | 1.160 / 1.152 / 1.157× |
| [8K](jointdw1.json) | 1.167× | 1.104× | 1.267 / 1.182 / 1.209× |

The gain is isolated to this layer and still misses 1.35×. The 8K forward ratio versus prior NVFP4 was 0.978× with unchanged forward kernels. Do not attribute forward speed changes to the tile choice. Reproduce on each board with `python -m benchmarks.tune_shared_situ_adjoint SCREEN OUT` using the [original 4K and 8K screens](../quant_prep/e32_decoder/stack/README.md) and add `--reverse` on GPU 1.
