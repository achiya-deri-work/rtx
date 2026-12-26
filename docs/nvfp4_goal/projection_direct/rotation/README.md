# Forward rotation for NVFP4 QKV and output projections

[Paired endpoints](pairs.csv) · [Training curves](trajectory.csv) · [Confidence limits](summary.csv) · [Original MXFP8 and direct NVFP4 controls](../duration/README.md)

**Keep the original direct NVFP4 arithmetic.** Refreshing signs worsened validation loss relative to that arithmetic on all four seeds. Static rotation was worse on three of four. Under a common BF16 readout, both rotation policies lost on every seed. Changing the evaluation basis alone cannot explain that result. No NVFP4 arm cleared the frozen MXFP8 loss and accuracy limits.

## Training results

Means over four seeds after 3,000 Muon updates. Late loss differences average steps 2,600–3,000 within seed. Throughput includes the optimizer and excludes validation and the first 100 steps. The rate and allocation apply to the whole decoder.

| Projection policy | Loss | Accuracy | Common BF16 loss | Late loss vs MXFP8 | k targets/s | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| MXFP8 | 0.82680 | 74.780% | 0.82386 | — | 334.2 | 0.858 |
| Original direct NVFP4 | 0.83312 | 74.609% | 0.82795 | +0.00605 | 295.4 | 0.826 |
| Static RHT16 | 0.83793 | 74.441% | 0.83403 | +0.00887 | 294.8 | 0.837 |
| Refreshed RHT16 | 0.84099 | 74.340% | 0.83513 | +0.01047 | 296.5 | 0.837 |

The upper one-sided 95% loss limits were +0.01627 for static and +0.01948 for refresh, above the +0.00166 margin. The corresponding lower accuracy limits were −0.609 and −0.715 percentage points, below the −0.121 threshold. The last five equal-time interpolated loss gaps were −0.00370 and +0.00005 against MXFP8. They cover different update numbers and training batches across arms, and the control was measured earlier. Use the paired fixed-token comparison to judge the precision change.

## What changed

Training can expose a token to the same weight quantization error repeatedly. We tested whether randomizing the basis of each 16-channel block helps, and whether a fixed basis is sufficient. For each projection let R be a block diagonal matrix with blocks D H / 4, where D contains 16 independent signs and H is the unnormalized order-16 Walsh–Hadamard matrix. Since R Rᵀ = I, (X R)(W R)ᵀ = X Wᵀ before quantization. The 4/6 fit sees the transformed values. This identity does not guarantee a reduction in quantization error.

The [CuTe packer](../../../../benchmarks/direct_rotation.py) loads eight BF16 values per lane. Lanes separated by 16 share a sign word and a scale. Three FP32 butterfly stages run within each lane and the fourth exchanges values between the two lanes. Both inputs go straight to the native NVFP4 layout. The fixed outer factors stay at 2⁻⁷ for X and 2⁻¹⁰ for W. There is no temporary rotated activation in device memory.

The original BF16 X and W feed the direct stochastic MS-EDEN backward. The surrogate gradient rule stays the same. A changed forward can still change the actual upstream gradient and the optimizer trajectory. The [tests](../../../../tests/test_direct_rotation.py) check the unquantized identity, all nonzero FP4 codes, scale bytes, exact dX and dW for identical incoming gradients, and RNG progression. The reference uses dyadic test inputs with exactly representable transforms. The only code equivalence is +0 versus −0.

## Paired protocol

The [driver](../../../../benchmarks/direct_rotation_duration.py) verifies the [original protocol](../duration/protocol.md), source digest, board per seed, data, initial weights, common step-zero readout and optimizer against the existing controls. The 18.23M D512 byte-level decoder uses NVFP4 SiTU, BF16 attention, RMSNorm and QK norm. Only QKV and O projections change. Seeds 711 and 713 ran on HOME GPU 0, 712 and 714 on GPU 1. Each saw 12,288,000 ordered targets, with 65,536 held-out targets every 100 updates. The two new arms reverse order across seeds on each card.

- **Static** uses one sign pattern per layer and projection throughout.
- **Refresh** uses a fresh sign pattern per layer and projection every optimizer step. A dedicated CPU generator produces the bank. The copy into the active buffer is included in training time.
- Both use the same fixed evaluation patterns for a given seed. Common evaluation reads out the trained weights with BF16 projections and BF16 SiTU. The two new arms must have identical initial native scores.

Both new arms reserve the same 4.40 MiB device sign bank for this experiment. Static deployment needs only one pattern per projection. The training comparisons reuse earlier controls, so differences in their wall-clock rates include run-to-run variation. Confidence limits use the four paired seeds and the frozen MXFP8 margins. The two comparisons are exploratory.

## Projection timing and numerical checks

[Percentiles and group ranges](timings.csv) · [GPU 0](gpu0.json) · [GPU 1](gpu1.json) · [Replay driver](../../../../benchmarks/compare_direct_rotation.py)

Each schedule matches its training arm. There was no additional tuning. Timings cover 4,096 local tokens and D512, including forward rotation inside packing. They exclude generation and refresh of the sign bank. The precomputed sign buffer stays fixed during timing. Each card used fullgraph Inductor and CUDA Graphs with reversed capture order on GPU 1. Four groups (ABBABAAB, BAABABBA, BAABABBA, ABBABAAB) separated by four seconds give 16 sample means of 12 replays per arm. Percentiles interpolate between sample means.

| Projection | GPU | F vs MXFP8 | B vs MXFP8 | F+B vs MXFP8 | F+B vs original NVFP4 |
|---|---:|---:|---:|---:|---:|
| QKV | 0 | 1.556× | 1.313× | 1.377× | 0.998× |
| QKV | 1 | 1.420× | 1.335× | 1.362× | 1.005× |
| O | 0 | 1.020× | 1.394× | 1.292× | 1.000× |
| O | 1 | 1.101× | 1.421× | 1.339× | 0.974× |

Three new input draws per card and shape passed exact gradient and RNG comparison against the original direct schedule. Captured outputs also matched eager rotation after changing sign masks. For fixed Gaussian operands, a single sign pattern gave about 12.3% relative L2 error versus FP32. Averaging 64 outputs with different signs reduced error to about 1.75%. Training makes a single prediction with changing inputs, weights and downstream gradients. This diagnostic did not predict the learning result.

## Reproduce

Use the original control directory with completed MXFP8 and direct NVFP4 records and its frozen margins. The rotation directory must be separate. Replace the GPU index with 0 or 1 for each shard.

```bash
for gpu in 0 1; do
    CUDA_VISIBLE_DEVICES=$gpu python -m benchmarks.direct_rotation_duration rotation controls --shard "$gpu" &
done
wait
python -m benchmarks.direct_rotation_duration rotation controls --report
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_direct_rotation rotation/gpu0.json
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_direct_rotation rotation/gpu1.json --reverse
python -m pytest -q tests/test_direct_rotation.py
```
