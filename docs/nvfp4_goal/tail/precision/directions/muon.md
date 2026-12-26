# Proposed head-wise Muon comparison

The [five-iteration training comparison and update diagnostics](../head_muon/README.md) are complete. The original proposal follows.

Start with Q, K and V independently split by output head. Keep O whole. The [current optimizer](../../../../../benchmarks/train_eden_projection.py) already separates Q, K and V, and gate and up. Its [batched implementation](../../../../../benchmarks/grouped_projection_muon.py) uses one Frobenius norm per logical matrix. The proposal changes the matrix boundaries for the first three weights only. No optimizer defaults have changed.

## What the reports support

[Kimi K3 §2.5](https://arxiv.org/pdf/2607.24653#page=10) splits all three momentum matrices by head to address differences in head scale. [GLM-5 Table 1](https://arxiv.org/pdf/2602.15763#page=5) tests this for MLA up-projections. Six of seven results improved over unsplit MLA. The [MiniMax M4 report](https://forceinjection.github.io/09_inference_system/minimax_m4/papers/minimax-m4-technical-report.pdf#page=9) also splits QKV and separately targets weak singular directions.

[DeepSeek V4.1 Flash §2.5](https://arxiv.org/pdf/2609.19969#page=14) names query and key weights. Its [main attention implementation](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/model.py) supplies a single KV tensor to sparse attention. [DeepSeek V4](https://arxiv.org/pdf/2606.19348#page=11) describes this shared key and value explicitly. The shared projection receives gradients from both uses. There is no independent V matrix to leave unsplit in that path. Multi-query attention also has only one shared KV head. A separate indexer key serves a different purpose.

## What changes in this decoder

For each 512 × 512 projection, operate on eight 64 × 512 blocks with independent normalization, batched over layers. This removes cross-head terms from the Gram matrix. It allows different heads to learn overlapping directions. It also removes the effect of a head's overall momentum magnitude on the normalization of its neighbors. A weak head dominated by noise could receive a larger update.

The Gram storage falls by 8×. The three dense products in one quintic iteration require about 11.3× fewer FLOPs for each split projection. This is an arithmetic estimate. End-to-end performance depends on batching, launch and memory costs.

The existing AdamW RMS matching factor stays at 0.2√512 for either shape. For exact full-row-rank polar factors both update RMS targets are identical. With a finite polynomial the achieved RMS can change. The RMS of the singular values after Frobenius normalization is 1/√64 per head versus 1/√512 for the full matrix. This alone changes the part of the polynomial sampled during training.

## Proposed sequence

1. Compare whole projections with split QKV at five iterations. Keep the same Nesterov momentum, clipping, decay, precision, initialization, tokens and [random draws](protocol.md). Compare both MXFP8 and NVFP4 projections at fixed NVFP4 SiTU. Report how much the paired precision gap changes alongside the absolute loss of both recipes.
2. Measure per-head momentum norm, achieved update RMS before weight decay, head dispersion and agreement with a BF16 gradient at the same weights and optimizer history. Include early and final layers. Keep the common BF16 readout alongside the native late loss. Treat a QK-only variant as a V ablation.
3. Separately test [DeepSeek's hybrid eight plus two iterations](https://arxiv.org/pdf/2606.19348#page=14) if small directions remain underrepresented. At normalized singular value 0.00001 the scalar polynomial maps to 0.00485 after five ordinary iterations and 0.686 after the hybrid schedule in real arithmetic. The slope at zero does not measure gradient noise amplification in a trained model.
4. Defer variance preconditioning and splitting O. The latter would split input columns and would change how heads interact at the output.
