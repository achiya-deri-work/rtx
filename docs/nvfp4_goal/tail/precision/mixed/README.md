# Which forward projections merit MXFP8 in NVFP4 training?

**V and O together had the lowest mean loss among the mixed recipes.** Using MXFP8 for the gate and up projection also helped. Combining the two interventions offered no clear additional late gain. Full MXFP8 retained the best fixed-token quality.

[Interactive learning curves](index.html) · [Protocol and commands](protocol.md) · [All recipes](summary.csv) · [Paired comparisons](effects.csv) · [Timings](timings.csv) · [Phase breakdown](phases.csv) · [Quality at matched time](equal_time.csv) · [Loss targets](targets.csv)

## What changes in training?

Use the same 16-block TinyStories decoder, four paired seeds and 12.288M targets per seed. All models use RMS prenorm, QK norm, FP32 RoPE, BF16 causal attention, five-step per-head QKV Muon and AdamW. In the mixed recipes only the indicated forward projections use MXFP8. Every other hidden projection and every hidden linear backward GEMM uses NVFP4. The two controls use their indicated precision for both passes. All three interventions retain the full NVFP4 control's stochastic stream.

| Hidden linear recipe | Late loss | Accuracy | Common BF16 loss | Native gap recovered | Peak allocated MiB |
|---|---:|---:|---:|---:|---:|
| MXFP8 control | 0.766266 | 76.277% | 0.766109 | 100% | 2,906 |
| NVFP4 control | 0.773651 | 76.108% | 0.771124 | 0% | 2,791 |
| MXFP8 gate/up | 0.771837 | 76.157% | 0.770080 | 24.6% | 2,772 |
| MXFP8 V and O | 0.771369 | 76.160% | 0.769383 | 30.9% | 2,772 |
| Both changes | 0.771602 | 76.184% | 0.770683 | 27.7% | 2,773 |

Late metrics average steps 2,600 through 3,000. Gap recovery divides the gain against ordinary NVFP4 by its loss penalty of 0.007385 against MXFP8. Peak allocation is the training worker's allocator measurement, including graph storage. It does not measure saved activation bytes alone.

| Change vs NVFP4 | Seeds with lower late loss | Mean change | Exploratory paired 95% interval |
|---|---:|---:|---:|
| Gate/up | 4/4 | −0.001815 | [−0.003492, −0.000137] |
| V and O | 4/4 | −0.002282 | [−0.005284, +0.000719] |
| Both | 3/4 | −0.002049 | [−0.005174, +0.001076] |

The combined change lowered mean loss by 0.02133 in the first five evaluations, then by only 0.00205 in the last five. Its late gain fell short of the sum of the separate gains by 0.00205. The interval for this shortfall was [−0.00267, +0.00677], so overlap and sampling variation remain plausible. No mixed recipe passed either frozen endpoint test against MXFP8. The same seeds informed earlier research choices and the intervals omit multiplicity correction.

## How much speed survives?

The V/O intervention retained 83–84% of the throughput gain from full NVFP4. It cost about 0.19 ms of forward time per complete update versus ordinary NVFP4, compared with 0.43–0.44 ms for gate/up. Combining both erased the forward advantage over MXFP8. The combined recipe still ran faster overall thanks to NVFP4 backward.

| Recipe | Complete updates vs MXFP8, GPU 0 / 1 | Forward ms, GPU 0 / 1 | Backward ms, GPU 0 / 1 | Estimated seconds to 0.78 |
|---|---:|---:|---:|---:|
| MXFP8 | 1.000× / 1.000× | 5.28 / 5.10 | 12.33 / 11.97 | 69.11 |
| NVFP4 | 1.050× / 1.052× | 4.68 / 4.51 | 11.57 / 11.22 | 67.07 |
| MXFP8 gate/up | 1.031× / 1.035× | 5.12 / 4.94 | 11.57 / 11.23 | 68.25 |
| MXFP8 V and O | 1.042× / 1.044× | 4.87 / 4.70 | 11.61 / 11.23 | 66.29 |
| Both changes | 1.026× / 1.028× | 5.30 / 5.12 | 11.58 / 11.22 | 68.02 |

Each speedup uses its own paired MXFP8 run. The MXFP8 row shows the pair against NVFP4. Full updates include Muon, AdamW, clipping and parameter refresh. Separate phase measurements isolate model forward and backward. Every timing replay reproduced the original loss, accuracy and gradient statistics. Instrumented and uninstrumented runs reached identical optimizer, model and RNG states. These results apply to one decoder shape and fixed schedules.

**Time to quality depends on the stopping point.** At 0.78, the estimated V/O time was 66.29 s against 69.12 s for its own MXFP8 control, a win on all four seeds. At 0.86, all four favored MXFP8, with 35.94 s against 49.71 s. The first completed window can move by hundreds of updates when a curve hovers near a threshold. Each estimate uses steady-state rates and 100-step evaluation spacing.

Across 11 late stopping points per seed the V/O recipe averaged −0.00024 loss versus MXFP8 at estimated equal time, with 21 wins in 44 overlapping comparisons. At the last stopping point the difference was +0.01772. These comparisons sample different parts of the training stream. They provide little evidence of a sustained advantage. Retain MXFP8 as the quality reference and V/O as the leading mixed recipe for a longer test.

## What changes at fixed weights?

[The separate evaluation](readout/README.md) changes forward precision on archived NVFP4 models without taking optimizer steps. At step 500, switching V and O reduced loss by 0.00051. Training with higher precision V and O from the beginning reduced mean common BF16 loss over the first five evaluations by 0.01497. The second measurement uses the same scoring arithmetic for both learned models. The large early gain therefore persisted in the weights. These two measures cover different windows and cannot be subtracted to assign a precise fraction to each mechanism.

Gate/up alone improved common BF16 loss by 0.00257 in the first window, trailed by 0.00181 at 2,000 and led by 0.00104 in the late window. A narrow sample of steps can reverse the apparent result. [Gate/up](gate/means.csv) · [V and O](vo/means.csv) · [Combined](both/means.csv)

## Implementation checks

The [fused gate kernel](../../../../../benchmarks/tail_mx_gate.py) saves the BF16 gate/up result and writes the NVFP4 gated product from FP32 accumulators. One MXFP8 matrix multiply replaces the original gate/up multiply. The layer still pays for NVFP4 input and weight packing used by backward. In the independent fixed-gradient test, swapping the saved pairs alone reproduced the mixed dX and gate/up gradients, and swapping just the packed product reproduced the mixed down gradient. This verifies that the original backward sees the changed representations.

The V/O intervention uses separate QK and V forward calls and a single QKV backward. Tests checked bitwise Q/K preservation and unchanged projection gradients at fixed inputs and upstream derivatives. The intervention can still change those upstream derivatives in real training. [Focused GPU tests](../../../../../tests/test_tail_mx_gate.py)
