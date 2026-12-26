# Forward correction experiment

Compare four changes to **both QKV and O** in the D512 TinyStories decoder. Measure learning at the same token count. Each run uses 3,000 updates, 4,096 byte targets per step and a disjoint validation split of 65,536 targets every 100 steps. Reuse the deterministic replay controls for seeds 711 and 713 on HOME 0 and 712 and 714 on HOME 1. Each seed uses the same initialization and data for all six arms. The four candidates rotate execution order across seeds.

Keep FP32 RMS prenorm before attention and before SiTU, QK RMSNorm, BF16 causal attention with RoPE, no sink, NVFP4 SiTU, Muon with five Newton–Schulz iterations and Nesterov on logical hidden matrices and AdamW on the remainder. Use the verified D512 grouped update for the new arms. Keep the direct NVFP4 backward and its stochastic scale draws fixed. Require the final RNG state to match the NVFP4 control. We compare quality only. The correction products, extra reductions and decoding are experimental.

Use the original packed projections for both controls in their respective formats. With X and W denoting BF16 operands, and Q denoting 1×16 NVFP4 4/6 encoding and decoding, start from Y = Q(X) Q(W)ᵀ. Write D(A) for the 16-channel group sums divided by four.

- Gain multiplies Y by the original-to-decoded norm ratios for each token and output row.
- Mean adds D(X) D(W)ᵀ − D(Q(X)) D(Q(W))ᵀ using BF16 matrix products. This replaces the constant direction in each group.
- Weight adds Q(X) Q(W − Q(W))ᵀ using another NVFP4 product.
- Both adds that same weight term plus Q(X − Q(X)) Q(W)ᵀ. It omits the product of the two residuals.

Report native held-out loss and accuracy at step 3,000, mean loss on steps 2,600–3,000, and the same evaluations using common BF16 arithmetic. Report paired changes against both uncorrected NVFP4 and the MXFP8 projection reference. Use the earlier [frozen margins](../duration/margins.json) as a descriptive screen only. The deterministic replay controls are a different cohort. Compute upper one-sided 95% loss and lower accuracy limits with t(3) = 2.353363. Four shared seeds and multiple exploratory comparisons cannot establish general equivalence.

## Follow-up

After the first individual endpoints, add activation-only correction Q(X − Q(X)) Q(W)ᵀ at the same seeds and budget. This completes the factorial comparison. For each operand report its average marginal change across both orders of introducing the terms. Their sum equals the joint change. The interaction is the joint change minus the two single changes. A negative loss interaction indicates more benefit when both are applied together.
