# Where SiTU gradient differences reach attention

[Protocol and reproduction](protocol.md) · [All training pairs](scores.csv) · [Eight propagation choices](propagation.csv) · [SiTU contributions](components.csv) · [Projection contributions](projections.csv) · [Local records](chain.csv) · [Previous gradient trace](../trace/README.md)

**SiTU dX explains most of the propagated discrepancy in O under Muon.** The most consistent Muon loss improvement in this study came from changing SiTU dX together with gate/up dW. The isolated dW intervention was much weaker, even though gate/up account for half the [squared update difference](../trace/README.md).

## Independent training

The D512 bidirectional encoder uses RMS prenorm, QK RMSNorm, BF16 attention, NVFP4 projections and a SiTU MLP. Each row changes only the listed derivatives to MXFP8 at every block. Lower loss is better. Entries are native validation nats per masked byte on 157,696 targets after 1,500 updates, averaged over three paired seeds per optimizer. The final two rows reuse [archived comparisons](../README.md). The interventions compute extra derivatives and have no speed qualification.

| MXFP8 derivatives | AdamW loss | Seeds improved | Muon loss | Seeds improved |
|---|---:|---:|---:|---:|
| None | 0.48820 | — | 0.45065 | — |
| Gate/up dW | 0.48716 | 2/3 | 0.44992 | 2/3 |
| Down dW | 0.48902 | 1/3 | 0.44933 | 1/3 |
| SiTU dX | 0.48517 | 3/3 | 0.45034 | 1/3 |
| Attention projections dX | 0.48240 | 2/3 | 0.44812 | 2/3 |
| SiTU dX and gate/up dW | 0.48759 | 1/3 | 0.44701 | 3/3 |
| All dX | 0.47838 | 3/3 | 0.44533 | 3/3 |
| All dX and dW | 0.47912 | 2/3 | 0.43888 | 3/3 |

The joint Muon intervention changed loss by −0.00549, −0.00448 and −0.00097. It improved all three seeds on the final four evaluations as well as on the additional window with a common MXFP8 readout. AdamW had the opposite ranking. Its attention result was particularly sensitive to seed 741, with changes of −0.01609, +0.00334 and −0.00466. Six seeds across two optimizers give limited evidence for generalization beyond this encoder and data shard.

## Which dX path moves V and O?

Keep all weight derivatives NVFP4. Compare each subset of the three input-gradient switches with the all-MXFP8-dX reference at the same pre-update state. For each raw weight gradient the last three columns allocate the squared difference by averaging the benefit of each switch over all six orders. These are shares of **propagated error only**. They cannot be interpreted as fractions of loss or of the overall update change.

| Optimizer | Weight gradient | Relative L2 difference | SiTU dX | O dX | QKV dX |
|---|---|---:|---:|---:|---:|
| Muon | O | 18.1% | 78.7% | 7.8% | 13.5% |
| Muon | V | 18.1% | 53.3% | 37.8% | 8.9% |
| Muon | Gate/up | 16.5% | 66.6% | 13.0% | 20.4% |
| Muon | All hidden | 17.4% | 72.4% | 13.0% | 14.6% |
| AdamW | O | 14.2% | 60.1% | 10.5% | 29.3% |
| AdamW | V | 10.6% | 38.7% | 45.3% | 16.0% |
| AdamW | All hidden | 12.4% | 51.3% | 20.0% | 28.7% |

O dX can affect V dW in the same block. O dX influences O dW only through later blocks. Across three seeds and 25 sampled steps, all variants preserved the last block's SiTU weight gradients exactly. O and QKV gradients there also matched whenever the downstream input-gradient choices agreed.

Against the broader reference with MXFP8 backward throughout, changing only SiTU dX cut Muon O-gradient disagreement from 19.5% to 12.2% and V from 18.8% to 14.0%. Changing every dX brought the all-hidden raw difference from 20.8% to 14.4%. Muon's FP32 update difference fell only from 37.4% to 35.9%. This separates the visible propagation into attention from the larger persistent disagreement in local weight updates.

## Inside SiTU backward

This separate decomposition holds the gradient arriving at the SiTU output fixed. The reference is analytical FP32 differentiation at the original BF16 input and weights. Relative errors are medians across 72 learned block observations per optimizer. The final five columns are mean contributions to squared local error using the [symmetric product decomposition](protocol.md). The small remaining arithmetic term is below 0.02% for each row.

| Optimizer and derivative | Relative error | Saved gate/up values | Incoming gradient pack | Down weight pack | Derivative pack | Final partner |
|---|---:|---:|---:|---:|---:|---:|
| Muon gate dW | 22.2% | 33.0% | 10.0% | 19.0% | 10.8% | 27.3% |
| Muon up dW | 21.7% | 31.1% | 10.2% | 19.4% | 11.3% | 28.0% |
| Muon dX | 20.3% | 29.5% | 12.3% | 16.1% | 16.6% | 25.5% |
| AdamW gate dW | 18.5% | 24.8% | 5.4% | 10.1% | 20.4% | 39.3% |
| AdamW up dW | 18.5% | 20.5% | 5.6% | 10.7% | 22.2% | 41.0% |
| AdamW dX | 14.1% | 22.2% | 8.0% | 9.0% | 24.1% | 36.6% |

The final partner is the activation X for dW and the gate/up weights for dX. The first three sources affect both derivatives. In Muon blocks 1–2 they account for about 71–72% of gate/up dW error and 69–70% of SiTU dX error. The first column of contributions includes the projection's input and weight quantization before the BF16 save. It does not imply that writing more bits to that save would fix the discrepancy.

Local O and QKV input-gradient errors on Muon states were 10.6% and 12.1%. Packing the incoming gradient contributed about 55% of each, and packing the projection weight about 45%. Their local norm ratios were 1.003 and 1.005. The larger discrepancies in V and O weight derivatives already include upstream changes.

## Does the derivative point matter for learning?

[Six more training runs](pre.csv) recomputed gate/up in BF16 solely to evaluate the SiTU derivative. Every gradient GEMM stayed NVFP4. The model used the original NVFP4 forward result and retained the original packed activation used by down dW. The additional BF16 GEMM makes this an isolation test.

| Optimizer | Native NVFP4 loss | BF16 derivative point | Seeds improved | Accuracy change |
|---|---:|---:|---:|---:|
| AdamW | 0.48820 | 0.48436 | 3/3 | +0.160 pp |
| Muon | 0.45065 | 0.44861 | 2/3 | +0.098 pp |

Muon improved on all three seeds in the last-four average, but seed 743 regressed by 0.00122 on the additional window. The common MXFP8 readout there favored the change in two seeds per optimizer. The intervention shows that forward projection error can enter the gradient through the local derivative, even when the forward result is held fixed at identical state. The isolated gain is smaller than changing the entire SiTU dX and gate/up dW pair under Muon.

Keep the production defaults. The next low-cost candidate is a better NVFP4 gate/up projection that can reuse its saved preactivation in backward. Test the derivative and forward effects separately. A trial that changes only the final derivative pack leaves the larger shared terms intact.
