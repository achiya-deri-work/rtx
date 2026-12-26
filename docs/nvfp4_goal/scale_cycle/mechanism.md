# What scale cycling changes

For each 16×16 weight block, the encoder compares two E2M1 grids. Each candidate divides the block maximum by either 6 or 4 and expresses that scale as an E4M3 number times an FP32 outer factor. The factor is the current maximum of the full bank divided by 1536. Under exact arithmetic the factor cancels. Rounding the inner scale to E4M3 makes the final grid depend on it.

A small change in the factor moves some weights across FP4 rounding boundaries without changing the 4/6 selection rule. We apply opposite offsets to the two banks across an eight-update cycle. The grid used to produce the forward payload is also used when reading its transposed partner for the input gradient. The outer factors for activations and the shared expert stay fixed to their usual formulas.

## What happens if the weights stay fixed?

We sampled 32,768 tiles across the [two frozen E128 checkpoints](../trained_inference/transfer/prefill/e128/README.md), covering every expert in every layer. Each cell below is the mean of eight bank measurements for one optimizer. Relative squared errors divide by the ordinary FP4 squared error on the same weights. [Per-bank values](probe.csv) · [Calculation](reproduce.md)

| Optimizer | Ordinary relative L2 | Mean squared error across phases | Squared error after averaging phases | Adjacent error cosine |
|---|---:|---:|---:|---:|
| Muon | 11.13% | 1.0000× | 0.6293× | 0.587 |
| AdamW | 11.13% | 0.9995× | 0.6255× | 0.580 |

Averaging the eight decoded tensors reduces squared error by 37–38%. The component of error aligned with the original weights remains about −0.9%. This average is a diagnostic. Training uses one phase per step with changing inputs, weights and routing decisions. It never evaluates eight products or forms the average. Quantization error can also affect nonlinearities and later routing before an optimizer accumulates gradients. A lower squared error of the averaged weights alone cannot predict a change in training loss.
