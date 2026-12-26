# Can better NVFP4 gate/up scales recover SiTU training quality?

**Keep the original 4/6 pack.** Testing adjacent scale codes and compensating the gate and up outputs improved the local representation. The mean reduction in late validation loss was small and uncertain. The extra packing slowed forward on both 5090s.

[Protocol and reproduction](protocol.md) · [Scale screen](summary.csv) · [Gain screen](gain/summary.csv) · [Operand errors by depth](operands.csv) · [Training summary](training/full12/summary.csv) · [Paired intervals](training/full12/means.csv) · [Seed effects](training/full12/effects.csv) · [Endpoint limits](training/full12/bounds.csv)

## Matched training

Each of four paired seeds saw 12.288M targets in the 16-block decoder with per-head QKV Muon, RMS prenorm, QK norm, FP32 RoPE and BF16 causal attention. The precision labels cover hidden projections in both passes. The candidate changes the two incoming packs to the SiTU gate/up GEMM and multiplies both preactivations by 1.012 before saving and gating. It retains the original backward rule and consumes the changed saved values. All losses below average the last five evaluations from steps 2,600 through 3,000.

| Recipe | Native loss | Accuracy | Common BF16 loss |
|---|---:|---:|---:|
| MXFP8 | 0.766266 | 76.277% | 0.766109 |
| NVFP4 4/6 | 0.773651 | 76.108% | 0.771124 |
| NVFP4 expanded scales and gain | 0.773303 | 76.127% | 0.770741 |
| [NVFP4 with recomputed BF16 SiTU weight gradients](../../situ_dw/README.md) | 0.771476 | 76.147% | 0.769064 |

The candidate reduced the mean native gap by 4.7%. The loss changes by seed were −0.001358, −0.001295, −0.000212 and +0.001471. The paired mean was −0.000348 with a 95% interval of [−0.002452, +0.001756]. The common BF16 mean change was −0.000382 [−0.002290, +0.001526]. Both frozen endpoint criteria against MXFP8 failed. At the single final evaluation the candidate lost to ordinary NVFP4 by 0.000931. The four seeds were also used to screen the changes.

## What the scale search fixed

On the original NVFP4 checkpoints, measure the same input and upstream derivative at blocks 1, 5, 11 and 16 across three checkpoints and four seeds. Each entry averages 48 measurements. The errors below are relative L2 against BF16. The last column uses a BF16 matrix multiply with the decoded gated product to isolate its contribution to the down weight gradient.

| Gate/up pack | Input error | Weight error | Gated product error | Aligned gain | Packed product error | Down gradient error |
|---|---:|---:|---:|---:|---:|---:|
| Original 4/6 | 8.70% | 8.74% | 13.82% | 98.64% | 16.15% | 14.43% |
| Four neighboring codes added | 8.14% | 8.15% | 12.94% | 97.54% | 15.36% | 13.72% |
| Same with 1.012 gain | 8.14% | 8.15% | 13.01% | 99.95% | 15.50% | 13.77% |

Aligned gain measures the component of the gated product along the reference, divided by the reference length. With compensation, the block means were 99.89%, 99.95%, 99.99% and 99.98%. The average product norm was 100.83% of the reference. Matching one component leaves substantial error in other directions.

Two screens tested 14 changes in 1,728 one-step replays, including 384 checks against archived controls. The compensated pack changed fresh probe loss by −98.5, −21.7 and −6.8 millionths of a nat per byte at steps 500, 1,500 and 2,800. All three intervals included zero. The full training experiment tested the combined change only. It cannot isolate the gain from the extra scale choices or attribute the remaining loss to backward arithmetic.

## Isolated layer speed

[GPU 0 samples](timing/full12-0.json) · [GPU 1 samples](timing/full12-1.json)

Warmed compiled training graphs for 4,096 tokens, D512, hidden 1,280. Speedups use independent paired comparisons on each board. The values in each cell give GPU 0 and GPU 1 respectively.

| Candidate relative to control | Forward | Backward | Combined |
|---|---:|---:|---:|
| Original NVFP4 / MXFP8 | 1.615× / 1.641× | 1.166× / 1.160× | 1.296× / 1.297× |
| Expanded scales and gain / MXFP8 | 1.543× / 1.532× | 1.161× / 1.164× | 1.274× / 1.274× |
| Expanded scales and gain / original NVFP4 | 0.949× / 0.934× | 0.999× / 0.999× | 0.983× / 0.981× |

All eight paired groups showed higher forward latency with the expanded pack. Backward differences changed sign across groups. Several individual samples varied by more than 2%. The combined loss of about 2% is specific to the layer. These numbers exclude attention, optimization and compilation.
