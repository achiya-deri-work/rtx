# Which gradient matters in D512?

[SiTU weight gradients by block and scale rounding by direction](local_dw/README.md) compares how much an intervention reduces the immediate update discrepancy and how much it changes held-out loss after training.

[SiTU dX channel rotation](channels/README.md) · [SiTU dW token rotation](tokens/README.md) · [Muon solver and SiTU directions](spectrum/README.md) · [Which O operand causes the spikes?](output/README.md) · [Early V spikes and the O input gradient](angle/README.md) · [SiTU backward operand study](source/README.md) · [Matched-state replay](trace/README.md) · [Interactive projection and block heatmaps](trace/index.html) · [Muon weight-gradient interventions](roles/README.md)

[Experiment](protocol.md) · [Per-seed results](paired.csv) · [Checkpoint means](means.csv) · [Final four checkpoints](late.csv)

**MXFP8 input gradients helped both optimizers. Muon also benefited from MXFP8 weight gradients.** With NVFP4 forward held fixed, swapping dX alone lowered validation loss on all six optimizer and seed pairs on both windows. At the final checkpoint, swapping only dW helped all three Muon seeds but just one AdamW seed on the larger window.

## Final scores

Mean over three seeds on the 157,696-target window after 1,500 updates. Every row runs NVFP4 forward for both training and validation. dX returns to the preceding layer. dW updates the current layer. These choices apply to QKV, O and the SiTU sublayer. The stand-alone [MXFP8 reference](../README.md) uses MXFP8 forward as well.

| dX | dW | AdamW loss | AdamW accuracy | Muon + AdamW loss | Muon + AdamW accuracy |
|---|---|---:|---:|---:|---:|
| NVFP4 | NVFP4 | 0.48820 | 85.224% | 0.45065 | 86.279% |
| MXFP8 | NVFP4 | 0.47838 | 85.547% | 0.44533 | 86.452% |
| NVFP4 | MXFP8 | 0.48814 | 85.255% | 0.44344 | 86.490% |
| MXFP8 | MXFP8 | 0.47912 | 85.520% | 0.43888 | 86.644% |

For Muon, switching dX alone recovered 45% of the mean gain available from switching both gradients. Switching dW alone recovered 61%. The contributions overlap. For AdamW, the dW change ranged from −0.00779 to +0.00703 nats per hidden byte, with a nearly zero mean.

## Sensitivity to checkpoint choice

The table averages native loss at updates 1,221, 1,314, 1,407 and 1,500 on the original 19,712-target window within each seed. Entries are differences from all NVFP4, then averaged across seeds. Negative is better.

| Change | AdamW | Muon + AdamW |
|---|---:|---:|
| MXFP8 dX | −0.00860 | −0.00645 |
| MXFP8 dW | +0.00016 | −0.01016 |
| Both | −0.00998 | −0.01470 |

All three seeds per optimizer improved on the late dX comparison. Muon also improved in all three for dW. The new split graph and the [earlier control graph](../README.md) have separate source hashes. Both control choices matched the archived training history and validation scores exactly through step 105 in all six comparisons. The mixed arms train from the same initialization for the full 1,500 steps. They compute both sets of local derivatives, so their throughput is unsuitable for comparing production kernels. Three seeds on a single shard do not establish equivalence.
