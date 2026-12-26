# Isolating token imbalance in SiTU down dW

The [D512 training protocol](../protocol.md) uses six blocks, 16 sequences of 512 tokens, RMS prenorm, QK RMSNorm, FP32 RoPE tables and bidirectional BF16 attention. QKV, attention output and SiTU run NVFP4 in both passes. Hold the optimizer, activation function, clipping, rotation width and rounding stream fixed. All experiments here are benchmark-only.

## Reduction and scaling

Write Y for the incoming BF16 output gradient, Z for the activation of the SiTU gate/up pair and H for the normalized signed order-16 rotation along adjacent tokens. The reference local gradient is YᵀZ in FP32, using SiTU recomputed from the saved BF16 preactivation. This isolates one operation within a quantized network. It does not measure error relative to an FP32 network.

[Reduction probe](../../../../../../benchmarks/measure_down_reduction.py) decodes the two actual rounded operands and applies the inverse rotation. Each token contributes a rank-one matrix. Compare the root sum of squared Frobenius errors divided by the analogous signal norm before summation, after summing within each sequence, and after summing the whole batch. The final inverse-rotation check agreed with multiplying the decoded rotated operands to within 0.000001 relative L2. The individual token errors are a decomposition of the rotated product. They are correlated by the rotation.

[Scaling screen](../../../../../../benchmarks/screen_down_balance.py) uses the same held batch at initialization and after 384, 756, 1,128 and 1,500 training updates. The archived loss, native down dW error and reconstruction plus tighter scaling control must all match exactly. Report medians over the 12 learned observations per block and optimizer. Comparisons within a training trajectory share states and validation data.

A row's Y proxy is the maximum absolute gradient. Its Z proxy is the largest of the 80 stored E4M3 forward block scales. Within each group of 16 tokens, divide each proxy by its own group maximum, flooring the denominator at 1e-30 and each ratio at 2⁻¹⁶. Call those relative peaks y and z. Use f = clamp(√(z/y), 1/16, 16) and F = diag(f). Since H is orthogonal and F is diagonal,

    (H F Y)ᵀ (H F⁻¹ Z) = Yᵀ F Hᵀ H F⁻¹ Z = Yᵀ Z.

The target is invariant before quantization. Scaling shifts range between the two operands to limit the effect of mixing high-gradient rows with high-activation rows from different tokens. The screen rounds the scaled Y back to BF16 before the native pack. The fused training kernel retains FP32 until packing. The methods can round differently. Both reuse the packed forward Z. The screen compares against the uncompressed Z reference.

The spread statistic is the square root of the ratio between the energy of all within-group pairings and the energy of the true pairs. For aᵢ = ‖Yᵢ‖² and bᵢ = ‖Zᵢ‖² we divide the sum over groups of mean(a) mean(b) by the sum over groups of mean(a b). This describes row mismatch and is not a quantization error bound.

## Training and checks

The [CuTe kernels](../../../../../../benchmarks/dense_token_balance.py) change only the SiTU down dW path. A 512-thread CTA owns 16 tokens. Each warp loads one Y row and the corresponding Z scales. Shared memory holds the two sets of maxima and the transposed, signed and balanced Y. The dX side of the dual pack uses the original Y. The Z transpose multiplies by the signed inverse factor before rotation. This adds one FP32 value per token, or 32 KiB of temporary storage per invocation at this shape. Launch count and GEMM precisions remain fixed.

The [training study](../../../../../../benchmarks/masked_token_balance.py) reproduces the first 105 updates and two validations of each archived NVFP4 control. Each intervention then trains from the matching initialization for 1,500 updates. Seeds 741–743 use identical data, masks and per-seed RNG progress across arms. The main endpoint uses 157,696 additional masked targets. The late average uses the last four original validation checks on 19,712 targets. A common MXFP8 readout tests the learned weights independently of native evaluation rounding.

[Verification](../../../../../../benchmarks/verify_token_balance.py) replays the [same 25 updates](../trace/protocol.md) per seed against MXFP8 backward with NVFP4 forward. The raw gradients outside down dW must agree, including the tied embedding. The per-block down gradient statistics in the partial arms must match the corresponding control or balanced arm. Whole-update results include clipping, which can couple matrices even when raw gradients agree. Late metrics use 33 paired observations per optimizer. The direct SiTU timing uses compiled CUDA graphs and 16 consecutive forward/backward pairs per sample. Complete training timings use 32 updates per sample and include the optimizer. Both use four groups with four-second gaps and alternating ABBABAAB, BAABABBA, BAABABBA and ABBABAAB orders or their complements. Build and validation are outside the timing windows.

## Reproduction

Use the [trace environment](../trace/protocol.md). Set CUDA_VISIBLE_DEVICES to 0 for adamw and 1 for muon on the original HOME host. Use one fresh shared output directory for both. Run the following commands for each optimizer, followed by the report command once both finish.

```bash
python -P -m benchmarks.measure_down_reduction "$opt" "$out"
python -P -m benchmarks.screen_down_balance "$opt" "$out"
python -P -m benchmarks.masked_token_balance "$opt" "$out"
python -P -m benchmarks.verify_token_balance "$opt" "$out"
python -P -m benchmarks.report_token_balance --root "$out"
```
