# D512 training with forward and backward precision chosen separately

[Separating input and weight gradients](gradients/README.md) · [Where Muon amplifies differences](gradients/trace/README.md) · [Individual projections](gradients/roles/README.md)

[Interactive comparison](index.html) · [Protocol and reproduction](protocol.md) · [Three-seed means and dispersion](means.csv) · [Per-seed scores](paired.csv)

**For Muon plus AdamW, switching the backward path to MXFP8 recovered 85% of the native NVFP4 loss gap on the larger validation window.** It reduced loss on every seed on both windows. The forward effect depended on the checkpoint. NVFP4 forward hurt early learning, but the difference faded by update 1,500. AdamW varied considerably across seeds.

These runs cover the 18.2M bidirectional encoder with 8,192 positions per update, RMS prenorm, QK RMSNorm, FP32 RoPE and BF16 attention. QKV, O and SiTU switch together. Each optimizer has three matched seeds and four precision combinations. All 24 trajectories finished 1,500 updates. All 12 controls reproduced the original training histories and validation scores. At fixed inputs and incoming gradients, both directions of the switch reproduced the designated outputs, input gradients, weight gradients and final RNG states exactly for each of the three sublayers in eager and fullgraph tests.

## Native scores at 1,500 updates

Evaluation uses each model's forward format on the additional 157,696-target window. Loss is in nats per hidden byte. Each value is a mean across seeds 741–743.

| Forward | Backward | AdamW loss | AdamW accuracy | Muon + AdamW loss | Muon + AdamW accuracy |
|---|---|---:|---:|---:|---:|
| MXFP8 | MXFP8 | 0.48164 | 85.431% | 0.43686 | 86.695% |
| NVFP4 | MXFP8 | 0.47912 | 85.520% | 0.43888 | 86.644% |
| MXFP8 | NVFP4 | 0.48115 | 85.531% | 0.44590 | 86.443% |
| NVFP4 | NVFP4 | 0.48820 | 85.224% | 0.45065 | 86.279% |

On the original 19,712-target window, the same change from all NVFP4 to MXFP8 backward moved Muon loss from 0.52077 to 0.50624. All MXFP8 scored 0.50773. Both windows score the same trained parameters, so they provide two views of three seeds. The sign of the remaining small gap depends on the window.

## Holding the evaluator fixed

Each row changes one phase from MXFP8 to NVFP4. All weights are evaluated with MXFP8 on the larger window. Entries give the paired mean loss change ± sample standard deviation across seeds. Positive values mean higher loss.

| Change | Other phase | AdamW | Muon + AdamW |
|---|---|---:|---:|
| Forward | MXFP8 backward | −0.00519 ± 0.00363 | −0.00220 ± 0.00343 |
| Forward | NVFP4 backward | +0.00424 ± 0.01575 | −0.00031 ± 0.00198 |
| Backward | MXFP8 forward | −0.00049 ± 0.00847 | +0.00905 ± 0.00561 |
| Backward | NVFP4 forward | +0.00893 ± 0.01479 | +0.01093 ± 0.00152 |

Changing backward to NVFP4 raised Muon loss in all three pairs under each forward format. AdamW with NVFP4 forward had two regressions and one improvement. Averaging away that interaction would obscure seed variation. Three seeds cannot establish equivalence or a general ranking.

## Why the checkpoint matters

Mean changes for Muon plus AdamW on the original validation window using MXFP8 evaluation. A change in forward holds backward at MXFP8. A change in backward holds forward at NVFP4. Together they sum to the all-NVFP4 training difference before rounding.

| Update | Change forward | Change backward | Both |
|---:|---:|---:|---:|
| 384 | +0.02027 | +0.03234 | +0.05261 |
| 756 | +0.00420 | +0.01973 | +0.02393 |
| 1,128 | +0.00060 | +0.01507 | +0.01568 |
| 1,500 | −0.00540 | +0.01483 | +0.00944 |

The [early precision switches](../precision_tail/README.md) changed both passes at once. These runs keep each direction fixed throughout and separate their effects. The crossed SiTU path deliberately recomputes local saved state in the chosen backward format. It measures the combined effect of the derivative, saved operands and gradient products. No hybrid timing or production default is implied.
