# Does changing SiTU input-gradient precision help attention?

[Method and reproduction](protocol.md) · [Matched gradients](replay.csv) · [Early V spikes](spikes.csv) · [Training summary](summary.csv) · [Paired seeds](seeds.csv) · [Loss curves](curves.csv) · [Interaction contrasts](effects.csv)

The two SiTU backward products have different consequences. The down weight and the incoming gradient produce the gradient of the GLU product. This feeds both the gate/up weight gradient and the input gradient. The gate/up product sends the input gradient to the preceding residual branch. A local change in that product reaches V and O through the residual stream.

We tested shorter signed Hadamard transforms on those two channel axes. Scale groups still cover 16 values. The training model is the 18.2M D512 bidirectional encoder with RMS prenorm, QK RMSNorm, FP32 rotary tables and BF16 attention. The four linear projections use the named precision in both directions. All NVFP4 variants use stochastic gradient scale rounding, identical forward arithmetic and the same optimizer settings. The GPU isolation test confirmed the expected changes in the two local weight gradients and verified the unchanged forward.

## Training at fixed tokens

Three paired seeds per optimizer, 1,500 updates of 8,192 positions each. Each cell reports mean loss in nats per masked byte over 157,696 held-out targets. Common evaluation reads each trained model through MXFP8. The speed columns include fresh weight preparation, the whole model and the optimizer. Signs alone means no mixing between different elements, with the random signs and scale grouping preserved.

| Change from standard NVFP4 | AdamW native | Common | vs MX | Muon native | Common | vs MX |
|---|---:|---:|---:|---:|---:|---:|
| MXFP8 reference | 0.48164 | 0.48164 | 1.000× | 0.43686 | 0.43686 | 1.000× |
| Standard, span 16 throughout | 0.48820 | 0.48539 | 1.297× | 0.45065 | 0.44559 | 1.217× |
| Signs alone for dW | **0.48397** | **0.48153** | 1.297× | 0.44978 | 0.44385 | 1.216× |
| Signs alone for down dX | 0.48856 | 0.48580 | 1.299× | 0.44993 | 0.44445 | 1.217× |
| Signs alone for gate/up dX | 0.48592 | 0.48334 | 1.299× | 0.45036 | 0.44478 | 1.216× |
| Signs alone for both dX | 0.48717 | 0.48460 | 1.299× | 0.44979 | 0.44378 | 1.217× |
| Four channels for both dX | 0.48726 | 0.48447 | 1.298× | **0.44862** | **0.44354** | 1.217× |
| Signs alone throughout | 0.48927 | 0.48612 | 1.299× | 0.44893 | 0.44388 | 1.218× |

Four-channel mixing reduced the Muon loss by 0.00425 and 0.00460 on seeds 741 and 742, then increased it by 0.00274 on seed 743. Its mean gain of 0.00204 recovered about 15% of the native gap. Accuracy rose from 86.28% to 86.41% versus 86.70% for MXFP8. The [previous two-token dW experiment with nearest scale rounding](../../../joint_rotation/README.md) achieved 0.44815 on these same seeds. There is little evidence for choosing between those effects.

With AdamW the best mean native loss still came from shortening the dW transform alone. Adding signs-only dX to that change raised mean loss by 0.00530. The earlier nearest-rounding experiment achieved 0.48328 with signs-only dW. Keep the default unchanged.

## Propagation into attention

For each sampled update, restore the exact pre-update state and compare the candidate to MXFP8 backward on the same NVFP4 forward. Report median relative L2 differences across 33 late observations per optimizer from steps 384–1,500. The raw columns show projection weight gradients. Update columns include clipping, the optimizer and the change to the FP32 hidden weights. The final column counts how often the complete hidden Muon update moved closer to the reference than standard NVFP4 did.

| Policy | Muon raw V | Muon raw O | Muon SiTU update | Muon all | AdamW all | Muon closer |
|---|---:|---:|---:|---:|---:|---:|
| Standard | 18.85% | 19.53% | 39.65% | 37.43% | 9.06% | — |
| Signs alone for dW | 18.85% | 19.53% | 37.93% | **36.22%** | 8.72% | 33/33 |
| Signs alone for down dX | 18.46% | 19.31% | 39.60% | 37.38% | 9.05% | 15/33 |
| Signs alone for gate/up dX | 18.55% | 19.19% | 39.74% | 37.50% | 9.03% | 18/33 |
| Signs alone for both dX | 18.59% | **19.12%** | 39.76% | 37.51% | 9.03% | 18/33 |
| Four channels for both dX | 18.47% | 19.27% | 39.90% | 37.63% | 9.04% | 14/33 |
| Signs alone throughout | 18.59% | 19.12% | 38.03% | 36.30% | **8.69%** | 33/33 |

Changing both channel transforms to signs alone reduced raw O error on 29 of 33 late Muon observations and reduced raw V error on 23. The effect weakened through the optimizer. Four-channel mixing gave the lowest mean Muon loss in this sweep but a slightly higher median update difference. The signs-only dW change, which preserved raw attention gradients exactly, had a larger effect on the hidden update. The three trajectories per optimizer limit how well these one-step comparisons predict learning.

Among 1,440 early V head observations through step 64, the number above 1.10× the corresponding MXFP8 backward norm moved from 274 to 260 for Muon with signs-only dX. It rose from 217 to 232 for AdamW. Shorter SiTU mixing leaves the [early O operand issue](../output/README.md) largely intact.

## Cost and limits

All 18 control runs reproduced their complete histories. Every NVFP4 policy stayed within 0.16% of standard complete-update throughput. None sustained 1.30× MXFP8. Incremental setup peaks across the NVFP4 policies stayed below 1,146 MiB on AdamW and 993 MiB on Muon. The corresponding MXFP8 control peaks were about 1,305 and 1,153 MiB. The average of the three median pre-clip norms ranged from 1.23 to 1.26 for NVFP4 AdamW and 4.55 to 4.62 for Muon. The highest Muon norm was 21.14 on the prior signs-only dW path versus 17.98 on the standard path. All histories and final optimizer states were finite.

All 42 paired NVFP4 endpoints had lower loss at estimated equal training time. MXFP8 received 1,157–1,160 updates on AdamW or 1,234–1,237 on Muon versus 1,500 on NVFP4. This advantage already held for the standard path. It does not resolve the fixed-token gap. [Timing groups](groups.csv) · [Time comparisons](clock.csv)

**Decision.** Keep the standard channel transform. For another numerical intervention, focus on a shared source of error before both SiTU derivatives, such as the down weight partner. Check [direct packing from BF16](../source/README.md) against the current decoded forward operand before combining it with shorter token rotation. Avoid adding channel span to throughput autotuning on this evidence.
