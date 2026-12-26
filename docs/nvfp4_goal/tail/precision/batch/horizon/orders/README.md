# Shuffled sequences and a common MXFP8 readout

On all four shuffled orders, the mixed recipe trailed MXFP8 with native evaluation at the previously fixed training time. Evaluating the **same weights** in MXFP8 reversed the result on all four orders. The matched-data loss penalty remained even after changing the readout.

[Protocol](protocol.md) · [Validation means](summary.csv) · [Intervals](effects.csv) · [Per seed](seeds.csv) · [Checkpoints](points.csv) · [Input hashes](orders.csv) · [Training](training.csv)

| Budget | Training format | Native loss | Native accuracy | MXFP8 readout loss | BF16 readout loss |
|---|---|---:|---:|---:|---:|
| Reference | MXFP8 | 0.583991 | 81.331% | 0.583991 | 0.583705 |
| Same data | NVFP4 | 0.590426 | 81.145% | 0.587662 | 0.587357 |
| Same data | Mixed | 0.589058 | 81.188% | 0.587037 | 0.586750 |
| Same projected time | NVFP4 | 0.587497 | 81.227% | 0.584680 | 0.584394 |
| Same projected time | Mixed | 0.585147 | 81.315% | 0.583152 | 0.582891 |

Mixed uses MXFP8 for V and O forward only and NVFP4 for all hidden linear backward products. These 12 runs keep the [preceding study](../README.md) implementation and stopping points. They do not measure the [faster training implementation](../../speed/protocol.md). The reference is 4,500 steps at 8,192 targets each. Projected time gives mixed 4,829 steps and full NVFP4 4,875 or 4,876. Each value averages five late checkpoints on 524,288 held-out targets. Only compare like orders within this table. Changing order itself moved the MXFP8 late loss from 0.612091 to 0.583991.

At the same projected time the paired 95% interval for mixed minus control native loss was +0.000398 to +0.001914, versus −0.001239 to +0.000003 in the original order. With the common MXFP8 readout it became −0.001524 to −0.000156. The all-NVFP4 recipe under the same readout had an interval of −0.000199 to +0.001575. Native evaluation added about 0.0020 loss to mixed and 0.0028 to NVFP4 compared with reading the same weights in MXFP8. This identifies an evaluation contribution. A remaining learning gap at matched tokens and the sensitivity to example order limit any claim of equivalence.
