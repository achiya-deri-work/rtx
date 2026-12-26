# Sparse Muon clipping study

**Keep the limit at 1.** Both alternatives worsened held-out loss on all
three seeds in both precision arms. Clipping frequency dropped by nearly
100 percentage points, yet the precision gap persisted. These results
do not support relaxing the global limit to recover NVFP4 accuracy.

| Global limit | MX / NV clipped | MX loss | NV loss | Gap | Common BF16 gap | MX / NV accuracy |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 99.44% / 98.22% | 0.90321 | 0.92098 | +0.01777 | +0.01422 | 72.267% / 71.847% |
| 4 | 2.06% / 1.61% | 0.91065 | 0.92699 | +0.01635 | +0.01371 | 72.128% / 71.595% |
| None | 0% / 0% | 0.91436 | 0.93301 | +0.01864 | +0.01619 | 72.024% / 71.487% |

At 4 the control worsened by 0.00743 nats and NVFP4 by 0.00601 nats.
The change in the gap was −0.00142 with an upper bound of +0.00064.
Without clipping the gap increased by 0.00087 with an upper bound of
+0.00719. Neither alternative passed either screen. With no clipping
the pre-update norm still exceeded 1 on 99.11% of MXFP8 and 98.11%
of NVFP4 steps. A high fraction alone is a poor diagnostic here.
This study cannot separate clipping the hidden matrices from clipping
the AdamW parameters, or establish longer-term effects.

[Paired results](matched.csv) · [Summary and bounds](summary.csv) ·
[Clip 4 runs](clip_4/sparse/muon/) · [Unclipped runs](clip_none/sparse/muon/)

## Design

Predeclared follow-up to the [81.9M sparse pilot](../sparse/README.md).
Keep the global gradient norm measurement. Change the limit from 1 to
4 or remove clipping entirely before the Muon and AdamW steps. Use
seeds 711–713, the same 600 steps and exactly the same models and data.
The new limits affect all parameters, including those managed by AdamW.
For each limit run the full MXFP8 and full NVFP4 arms on the same GPU.

Primary contrast is the change in paired NVFP4 minus MXFP8 final native loss
relative to threshold 1. Report all three seed differences, accuracy and
common BF16 readout. Judge a reduction as promising only if the one-sided
95% upper paired Student limit for the change in gap is below zero and
NVFP4 absolute mean loss improves. A smaller gap from a weaker control
does not qualify. For a precision noninferiority screen use the prior MXFP8
seed standard deviations as provisional margins, +0.0026981 nats and
−0.02573 accuracy points. Require both one-sided bounds inside the margins.
No multiplicity adjustment. These repeated seeds are exploratory.

## Reproduction

Use the checkout and data described in the [sparse study](../sparse/README.md).
The limit-1 control is reused without retraining. The new clipping options
leave the original threshold as the default. The no-clip control measures
the total norm without mutating gradients. Use a fresh output directory.
GPU 0 ran MXFP8 then NVFP4 at 4. GPU 1 ran the opposite order without
clipping. Each precision pair shares hardware. Quantization, data order,
weights, learning rate and optimizer ownership are unchanged.

```bash
out=$(mktemp -d)
for clip in 4 none; do
    for arm in mx fixed; do
        python -m benchmarks.train_eden_projection "$out" "$arm" --stack --sparse --muon --grad-clip "$clip"
    done
done
python -m benchmarks.report_eden_clip docs/nvfp4_goal "$out"
```
