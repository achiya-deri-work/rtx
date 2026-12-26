# How much does rounding SiTU operands twice matter?

[Paired training results](scores.csv) · [Gradient and update differences](replay.csv) · [Method and reproduction](protocol.md) · [Original gradient trace](../trace/README.md)

**Reusing the packed forward input accounts for a measurable part of Muon's gate/up update difference.** Reading the original BF16 input for that derivative reduced the relative difference from 40.0% to 32.5%. That change alone had no consistent Muon loss benefit. Keep the current defaults.

## Checking V and O separately

Each measurement starts at the same NVFP4-trained state. Only the backward path changes. The reference uses MXFP8 backward on the same NVFP4 forward. Treat the differences as disagreement between numerical implementations. The 33 late observations span three seeds and 11 sampled updates between 384 and 1,500. Medians here pool all 33 observations. The [original stage table](../trace/README.md) took the median within each step first, which shifts some numbers slightly.

| Muon gradient | Pooled norm ratio | Individual p05 | Individual p95 | Largest sampled ratio | Relative L2 difference |
|---|---:|---:|---:|---:|---:|
| V | 0.984 | 0.949 | 1.020 | 1.077 | 18.8% |
| O | 0.997 | 0.986 | 1.004 | 1.008 | 19.5% |

The individual ratios compare 1,584 V head gradients and 198 O matrices across six blocks. There is little evidence of sustained inflation. The relative difference includes changes of direction. To separate the two effects for each matrix, use

$$
\|a-b\|^2=(\|a\|-\|b\|)^2+2\|a\|\|b\|(1-\cos(a,b)).
$$

Sum the first term across logical matrices and divide by the total squared difference per observation. Changes in length accounted for a median **0.565%** of the raw squared gradient difference across the seven hidden projections, and **0.043%** of the squared FP32 master update difference. The remaining difference is angular at this matrix granularity. A change in direction can include changes in the magnitude of individual components.

## Isolating the extra rounding

The usual backward kernel decodes the packed forward tensors, rotates them and quantizes them again. The variants read the original BF16 input X, the original BF16 weights W, or both for this rotation. The projection, gate/up and down GEMMs still use NVFP4. The packed SiTU output used for down dW stays fixed.

| Muon relative difference | Baseline | X | W | X and W |
|---|---:|---:|---:|---:|
| O raw gradient | 19.5% | 19.5% | 17.9% | 17.9% |
| All raw gradients | 20.8% | 20.7% | 19.9% | 19.7% |
| Nesterov input | 13.0% | 12.9% | 12.5% | 12.4% |
| Newton–Schulz output | 35.9% | 33.6% | 35.5% | 33.2% |
| Gate/up master update | 40.0% | 32.5% | 39.6% | 32.1% |
| Down master update | 39.6% | 39.6% | 39.4% | 39.4% |
| All master updates | 37.4% | 34.1% | 37.1% | 33.7% |

Changing X alone preserved every other raw hidden weight gradient and the tied embedding gradient exactly. Changing W affects dX and reduced O gradient disagreement in all 33 late comparisons, even with O's own kernels unchanged. This provides direct evidence of error propagating into attention from SiTU. Global clipping can also change other updates slightly when one weight gradient changes.

## Does that help training?

Mean validation loss in nats per masked byte after 1,500 steps on the additional 157,696 targets. Each variant trains independently from the same three initializations. Wins count seeds below the corresponding all-NVFP4 baseline.

| Backward source | AdamW loss | Wins | Muon + AdamW loss | Wins |
|---|---:|---:|---:|---:|
| Packed baseline | 0.48820 | — | 0.45065 | — |
| Original X | 0.48453 | 3/3 | 0.45159 | 2/3 |
| Original W | 0.48714 | 1/3 | 0.45273 | 1/3 |
| Original X and W | 0.48985 | 1/3 | 0.44800 | 2/3 |
| [MXFP8 backward throughout](../../README.md) | 0.47912 | 2/3 | 0.43888 | 3/3 |

For Muon, changing both sources moved loss by −0.00528, −0.00531 and +0.00262. The −0.00266 mean is smaller than the 0.00457 paired sample standard deviation. The mean change was −0.00231 across the last four original evaluations. AdamW's X-only change helped on all three seeds on the larger window and two of three on that late average. Neither result justifies a general change to saved tensors. This study measures learning and gradients only. It gives no throughput or peak memory qualification.

The [down dW follow-up](../down/README.md) separates the incoming gradient, packed activation and preactivation contributions. No change to Muon or the attention recipe was tested here.
