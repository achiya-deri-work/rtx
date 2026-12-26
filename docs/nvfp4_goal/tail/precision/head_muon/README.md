# Head-wise QKV Muon on the D512 decoder

[Interactive results](index.html) · [Protocol](protocol.md) · [Why split QKV](../directions/muon.md) · [Seed scores](seeds.csv) · [Summary](summary.csv) · [Paired estimates](means.csv)

**Use head-wise QKV as the next experimental Muon baseline for this decoder.** At fixed NVFP4 SiTU, all four seeds improved late validation loss and accuracy at each projection precision. Keep the public optimizer behavior unchanged. The result concerns a short byte-level training run on one model shape.

Each run trained on the same 12.288M TinyStories targets with 16 blocks, eight 64-wide heads, BF16 causal attention, QK norm, FP32 RoPE and RMS prenorm. The only optimizer change was splitting each Q, K and V momentum matrix into eight independent 64 × 512 views. O stayed whole, gate and up stayed separate and all runs used five Newton–Schulz iterations with Nesterov. Seeds 713–716 were paired by GPU, initialization, targets and precision-specific rounding budget. The NVFP4 SiTU runs also aligned random draws between projection choices.

## Matched full MXFP8 reference

The all-MXFP8 follow-up also improved late loss on all four seeds, from 0.771195 to 0.766266. Mean accuracy rose from 76.146% to 76.277% and the fraction of clipped steps fell from 58.88% to 43.01%. This gives 12 lower late losses in 12 matched comparisons across three precision recipes, with four independent seeds. The full MXFP8 change had a paired 95% interval of [−0.01093, +0.00108]. This control uses MXFP8 SiTU and has its own rounding budget.

The native all-NVFP4 loss penalty against all-MXFP8 was 0.007060 with whole matrices and 0.007385 with head-wise Muon. The paired change in that penalty was +0.000326 with a 95% interval of [−0.00715, +0.00780]. Head-wise NVFP4 trailed head-wise MXFP8 on all four seeds. The mean accuracy deficit was 0.169 percentage points. With common BF16 readout the loss gap was 0.005015.

Neither NVFP4 SiTU variant passed both original frozen endpoint criteria versus the archived whole-matrix MXFP8 control. Neither passed the [like-for-like head-wise endpoint tests](head_bounds.csv) using the same margins. Do not compare a new optimizer against an old one to qualify a precision change. These runs did not measure controlled throughput.

## Learning with NVFP4 SiTU

Each row averages four seeds and the last five evaluations from updates 2,600 to 3,000. The native readout uses each training precision. The common readout uses BF16 at the same weights. Clipping is the percentage of all updates whose gradient norm exceeded one.

| QKV and O both passes | Muon | Native loss | Native accuracy | Common BF16 loss | Clipped |
|---|---|---:|---:|---:|---:|
| MXFP8 | Whole | 0.775973 | 76.029% | 0.774261 | 60.83% |
| MXFP8 | Head | 0.770050 | 76.200% | 0.768664 | 43.88% |
| NVFP4 | Whole | 0.778255 | 75.982% | 0.774820 | 59.75% |
| NVFP4 | Head | 0.773651 | 76.108% | 0.771124 | 44.24% |

The optimizer helped both projection choices most at the start. All differences below are head-wise minus whole. The interaction is the change in the NVFP4 projection loss penalty when switching to per-head Muon. A negative interaction favors NVFP4.

| Window end | MXFP8 loss change | NVFP4 loss change | Interaction | Paired 95% interval for interaction |
|---|---:|---:|---:|---:|
| 500 | −0.05093 | −0.05751 | −0.00658 | [−0.01227, −0.00089] |
| 1,500 | −0.01150 | −0.01458 | −0.00308 | [−0.00717, +0.00102] |
| 3,000 | −0.00592 | −0.00460 | +0.00132 | [−0.00251, +0.00514] |

Late loss improved by 0.00460 for NVFP4 projections with a paired 95% interval for the change of [−0.00668, −0.00253]. For MXFP8 projections the interval was [−0.01100, −0.00085]. The late gap between the two projection choices widened on two seeds and narrowed on two. The data support an optimizer benefit. A persistent NVFP4-specific gain remains uncertain. See [seed effects](effects.csv) and [learning curves](curves.csv). These exploratory intervals use four seeds, with overlapping windows and no multiplicity correction.

## A controlled look at one update

At the final head-wise training states, use the same BF16 activations, derivatives, clipping coefficient and momentum for each hypothetical step. Only the QKV dW product changes. For each optimizer choice, the reference uses a BF16 dW with that same choice. Values average relative L2 errors per head, giving equal weight to heads, blocks and seeds. The next-step calculation does not train on validation data.

| Training projections | dW tested | Whole update error | Per-head update error |
|---|---|---:|---:|
| MXFP8 | MXFP8 | 9.15% | 5.44% |
| MXFP8 | NVFP4 | 26.25% | 15.19% |
| NVFP4 | MXFP8 | 7.47% | 4.76% |
| NVFP4 | NVFP4 | 22.65% | 13.97% |

With NVFP4 dW the mean head error decreased in all 384 block, projection and seed comparisons across these two recipes. Those measurements share training histories. They are not independent trials. On NVFP4-trained weights the mean cosine rose from 0.9692 to 0.9874. The BF16-gradient update RMS rose from 0.1719 to 0.1821 despite unchanged nominal LR matching. Its within-projection coefficient of variation fell from 1.54% to 1.09%. A change in effective step size could explain part of the learning improvement. [Projection means](diagnostics.csv) · [Layer means](layers.csv) · [Seed and layer detail](blocks.csv)

### Why the first block deserves a separate check

The [first-block follow-up](../first_dw/README.md) found no late loss benefit from upgrading just its QKV weight gradient to BF16 or MXFP8.

On the NVFP4 states, per-head update error using NVFP4 dW was 40.41% in block 1 versus 12.20% in block 16. A byte-level model has a special constraint here. At the first QKV input, repeated token IDs have identical vectors. Position enters later through RoPE. If the input matrix X has only u different rows, the exact single-batch product dYᵀX has rank at most u. That statement does not bound the rank of accumulated momentum, rounded gradients or the next Muon update.

The [verified token windows](distinct_tokens.csv) contained a median of 49 distinct input IDs per 4,096 targets. In 2,991 of 3,000 updates there were fewer than 64. The diagnostic batch had 43, including ID 256. This is one plausible source of sensitivity. Check a wider vocabulary before extrapolating the first-block behavior.

## Five iterations versus eight plus two

Use only the four head-wise all-MXFP8 final states for this extra diagnostic. Training always used five iterations. For each hypothetical update, compare the low-precision and BF16 dW products with the same momentum, matrix boundaries and polynomial. [Summary](hybrid_sensitivity.csv) · [Projection detail](hybrid.csv) · [Block detail](hybrid_blocks.csv)

| Head-wise update error | MXFP8 dW, five | MXFP8 dW, 8+2 | NVFP4 dW, five | NVFP4 dW, 8+2 |
|---|---:|---:|---:|---:|
| Block 1 | 22.52% | 33.88% | 49.72% | 55.04% |
| Blocks 2–16 | 4.36% | 3.91% | 12.99% | 12.22% |
| All blocks | 5.50% | 5.78% | 15.28% | 14.89% |

The hybrid brought BF16-gradient update RMS from 0.1814 to 0.2001. Applying it to whole projections raised the mean NVFP4 update error from 26.49% to 35.63%. In head-wise mode the later layers gained modestly, while block 1 got worse in both precisions. The first training comparison worth making is to keep five steps in block 1 and test the hybrid on QKV in blocks 2–16. Include a control for the roughly 10% increase in achieved RMS. The single-update diagnostic cannot establish convergence.
