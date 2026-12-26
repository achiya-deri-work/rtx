# Shared Hadamard and scale fitting on QKV and O

Compare a 2 × 3 factorial at 3,000 updates with four paired seeds. The first factor is identity vs a static randomized 128-point orthonormal Hadamard transform on the reduction dimension. X and W share the basis. Use independent signs across the 512 channels and the twelve projections. The second factor is scale selection.

1. **4/6** chooses the lower squared reconstruction error of two candidate scales from the block maximum.
2. **EDEN nearest** uses a provisional E8M4 scale truncated from the block maximum divided by six. It rounds normalized values to E2M1. It then adjusts the scale by the squared norm divided by the inner product of normalized values and codes. Round the adjusted scale to BF16 then nearest E4M3.
3. **EDEN stochastic** uses the same codes and adjusted scale. It randomly selects adjacent E4M3 values according to the position between them. A separate Philox key per update and projection and distinct X and W counters keep the backward random stream aligned. Validation uses fixed keys.

Use fixed outer multipliers 2⁻⁷ for X and 2⁻¹⁰ for W in every arm. This adapts MS-EDEN to a single forward pack with no tensor-wide maximum reduction. Quantization groups stay at 16 channels. The NVFP4 GEMM and direct backward stay fixed. Additional controls are MXFP8 projections and two-sided NVFP4 error correction. They do not enter the rotation interaction.

The interaction is (rotated − unrotated) under each EDEN variant minus (rotated − unrotated) under 4/6. A negative interaction in loss favors rotation more with EDEN. Check each pair of absolute effects before interpreting this contrast. Use both final and late native validation (mean of steps 2,600–3,000), accuracy and a common BF16 evaluation. Compare paired changes within the four independent initializations using the earlier [quality protocol](../forward_correction/protocol.md), controlled data, fixed RMS prenorm, QK RMSNorm and five-iteration Muon. These are quality experiments. No speed claim follows.
