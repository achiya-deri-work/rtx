# Why the packed ViT update slowed down

19 December 2026 · RTX 5090 · Torch 2.14.1+cu132 · [Measurements](packed_mlp_diagnosis.json.gz)

These measurements motivated the [fused derivative and tuned forward](packed_swiglu.md).
They describe the earlier schedules.

The [RMSNorm model](packed_imagenette_rms.md) spends less time on the
MLP forward pass than the [GELU model](packed_imagenette.md), but more
on backward. Across the six blocks, Nsight Systems recorded the following
times with RTX MXFP8 attention. Each MLP span counts overlapping kernels
once and excludes surrounding norms. The last GELU block includes a fused
residual. Timings come from separate traces and are diagnostic.

| Pack | GELU forward / backward ms | MXFP8 SwiGLU forward / backward ms | Gate/up recomputation inside backward ms |
|---|---:|---:|---:|
| Mixed | 1.54 / 3.18 | 1.26 / 3.73 | 0.93 |
| Outlier | 1.54 / 3.19 | 1.27 / 3.74 | 0.93 |
| Resized | 1.43 / 2.92 | 1.17 / 4.02 | 0.86 |

The last column includes operand packing and the fused derivative. Saving
the gated product supplies down dW. SiLU backward still needs the individual
gate and up values. Repeating their projection adds 2/9 to the nominal
linear FLOPs of the equal-parameter forward and backward. Those repeat
products use MXFP8, so the FLOP ratio alone cannot predict elapsed time.

## Batch scaling and recomputation

We used the third block of the trained seed 913 classifier, holding its
input and upstream gradient fixed within pairs. For the scaling probe we
truncated or repeated rows of the mixed batch. The MLP only sees a token
matrix. Increasing image count at fixed total tokens leaves that matrix
unchanged. All numbers below cover forward and all three gradients.

| Tokens | Compiled BF16 GELU ms | RTX MXFP8 SwiGLU ms | Paired latency increase |
|---|---:|---:|---:|
| 16,384 | 0.731 | 0.844 | 15.6% |
| 32,768 | 1.390 | 1.670 | 20.2% |
| 65,536 | 2.709 | 3.314 | 22.2% |

At 16,384 tokens, compiled BF16 **SwiGLU** with the same projection weights
took 0.817 ms against 0.855 ms for MXFP8 (+4.7% paired). The GELU comparison
changes both architecture and precision. This sweep shows little throughput
gain above 16K for this shape. It cannot establish hardware saturation.

For a second experiment we retained the gate/up pair as well as the gated
product. Both paths used the same MXFP8 schedule. The forward epilogue
stores both preactivations. A separate derivative kernel loads them.

| Tokens | Recompute ms | Save BF16 pair ms | Paired latency change |
|---|---:|---:|---:|
| 4,096 | 0.237 | 0.212 | −10.4% |
| 14,176 | 0.851 | 0.815 | −4.2% |
| 16,384 | 0.874 | 0.842 | −3.7% |
| 32,768 | 1.723 | 1.684 | −2.3% |
| 65,536 | 3.422 | 3.348 | −2.1% |

On the **full mixed-image step**, saving BF16 gate/up added 64 MiB per
layer (384 MiB across the model) and reduced latency by just 0.86%,
inside the 2% screening tolerance. A separate paired trace showed 0.21 ms
extra forward time and 0.52 ms for the replacement derivative versus
0.96 ms for packing and recomputing. Saving gate/up in MXFP8 instead
increased full-step latency by 2.22%. Both experiments preserved the
forward logits exactly. Rounding preactivations changes the gradients.
These alternatives have no training-quality qualification.

## Resized images

14,176 rows miss the multiple-of-128 requirement for the fused saved-product
down-dW preparation. The fallback spends 0.25 ms across six layers decoding
hidden activations and uses different quantization and stream schedules.
Padding only MLP backward to 14,208 rows with zeros and using its tuned plan
reduced the update from 12.080 to 11.703 ms (−3.09% paired). The graph
retained the exact logits. An earlier experiment that also padded forward
changed logits by up to 0.01372 absolute and was excluded. This is a
benchmark-only candidate for tail handling. The runtime defaults are unchanged.

## Measurement details

* RTX tuned each of the six row counts using 12 training trials and six
  paired qualification rounds in outer capture mode with BF16 dW disabled.
  The classifier plans were reused for 14,176 and 16,384. Inductor used the
  same static fullgraph max-autotune policy for the architecture comparisons.
  We fixed the selected MLP schedules when testing preactivation storage,
  without a separate search for experimental epilogues.
* Each pair used one card, five warmups per arm and 16 CUDA-event samples per
  arm with `ABBABAAB BAABABBA BAABABBA ABBABAAB` and four-second gaps.
  The tables show pooled medians and the median of group latency ratios.
  Some individual samples exceeded 2% variation. Group spread exceeded two
  points at 4,096. Full updates restore weights and optimizer state outside
  timing. Isolated probes exclude the optimizer, normalization and residual.
* [Diagnostic script](../../benchmarks/diagnose_vit_swiglu.py) uses private
  hooks for the specific prequantized plans. Run each comparison in a fresh
  process with the seed 913 FA4-trained RMSNorm checkpoint. Pass the original
  GELU checkpoint to `--gelu` or use `--dense` for BF16 SwiGLU. The default
  compares recomputation against saved BF16 gate/up. Use `--full` to include
  the classifier and `--full --pad-plan` with the 14,208-row plan to test
  padding. The measurements include serialized plan dictionaries and raw groups.
