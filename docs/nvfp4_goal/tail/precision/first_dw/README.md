# Higher precision for the first QKV weight gradient

**Keep NVFP4 for this gradient.** The largest measured local update error was in block 1. Upgrading only that weight gradient improved late validation loss on one of four seeds for each format. Neither upgrade showed a reliable gain over the NVFP4 control.

[Protocol](protocol.md) · [Summary](summary.csv) · [Seed scores](seeds.csv) · [Paired estimates](means.csv) · [Differences by seed](effects.csv) · [All windows](windows.csv) · [Endpoint bounds](bounds.csv)

| Linear recipe | Late loss | Accuracy | Common BF16 loss | Clipped steps |
|---|---:|---:|---:|---:|
| MXFP8 throughout | 0.766266 | 76.277% | 0.766109 | 43.01% |
| NVFP4 throughout | 0.773651 | 76.108% | 0.771124 | 44.24% |
| NVFP4 with first QKV dW in MXFP8 | 0.774655 | 76.087% | 0.772143 | 43.98% |
| NVFP4 with first QKV dW in BF16 | 0.774378 | 76.083% | 0.771726 | 43.76% |

The eight new runs use the [head-wise Muon controls](../head_muon/README.md), with four matched seeds on the same two RTX 5090s. Each run saw 12.288M targets. Loss and accuracy average the five held-out evaluations from updates 2,600 to 3,000. Clipping covers all updates. Causal attention uses BF16 throughout.

| First QKV dW change from NVFP4 | Loss change at 500¹ | At 1,500¹ | At 3,000¹ | Paired 95% interval at 3,000¹ |
|---|---:|---:|---:|---:|
| MXFP8 | +0.00021 | +0.00179 | +0.00100 | [−0.00040, +0.00241] |
| BF16 | +0.00155 | +0.00266 | +0.00073 | [−0.00115, +0.00261] |

¹ Each column uses the five evaluations ending at the indicated update. These exploratory intervals use four paired differences. Both intervals include zero. The separate frozen tests use only the final evaluation. Neither upgrade cleared the loss or accuracy limit against all-MXFP8.

At fixed input and upstream gradient the test checks that forward, dX and RNG state are unchanged and that dW equals the specified reference. The audit checks initial scores, training inputs, optimizer configuration, board, source, final RNG and distinct trained weights. No timing claim follows because the diagnostic still prepares the original NVFP4 operands.

The [original diagnostic](../head_muon/README.md) found 40.41% mean relative update error in block 1 versus 12.20% in block 16. The current result weakens the case for targeting a layer based solely on this statistic. It leaves open whether a coordinated change across many layers, a different vocabulary or changes to the forward pass would help.
