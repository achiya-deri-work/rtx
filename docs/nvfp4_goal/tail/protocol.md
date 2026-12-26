# Last-block forward precision and residual scaling

The [supplied discussion](../../../papers/NVFP4%20Layer%20Precision%20Research.pdf) motivates two separate questions. Does a forward-only change near the loss improve training? Does controlling the scale of additions to the residual alter the answer? A full-block high-precision tail also changes Q, K, gate/up and backward. This study keeps those NVFP4 throughout.

## Model and controls

Use an eight-block dense causal byte decoder, width 512, eight 64-wide heads, SiTU intermediate width 1,280, no dropout, QK RMSNorm, RoPE, BF16 attention, tied BF16 embedding and vocabulary head. A follow-up doubles depth with the same width and four protected blocks. Every branch starts with RMSNorm. Keep the final RMSNorm. There are 4,096 predictions per update, from eight sequences of length 512. Each run trains on the first 1,000 batches of the same TinyStories byte file, then scores the disjoint last 16 batches every 100 steps. Each point uses 65,536 predictions. We report cross entropy in nats per byte and top-1 accuracy. “Late” averages the three validations at steps 800, 900 and 1,000. These points share the same targets. Seeds are the experimental units.

The [model adapter](../../../benchmarks/nvfp4_tail.py) starts new controls for this study. The older decoder enables post-branch RMSNorm, multiplies embeddings by √D and chooses output-weight sigma using one-based layer index. Its default Torch truncation parameters give absolute bounds of ±2. Those settings would change the interpretation of the proposed initialization. Here embeddings enter without the multiplier, depth L is the full number of blocks and post-branch RMSNorm is an explicit arm. The repository defaults and earlier training studies stay unchanged.

Draw every linear and embedding matrix in FP32 using the inverse normal CDF restricted to ±2 standard deviations. Use sigma 0.02 for embeddings, QKV and gate/up. Output and down use 0.02 / √(2L). Round inward at the truncation limit when necessary so that casting to BF16 cannot cross the bound. Sigma denotes the underlying normal scale. The truncated distribution has standard deviation about 0.8796 times sigma. The stronger output initializations use exactly the same random draws with new magnitudes for O and down.

## Intervention map

| Label | Computation |
|---|---|
| pre | Add each branch to the residual in BF16. No post-branch normalization or gain. |
| mx, bf16 | Upgrade only named projection forwards to real MXFP8 or BF16 GEMMs. V is the final third of fused QKV, O is attention output, D is SiTU down. Digit 1–4 counts backward from the final block. |
| unit | Apply an extra RMSNorm after each branch before addition, with trainable per-channel gain initialized to 1. |
| sandwich | Apply that same RMSNorm with direct trainable gain initialized to 0.02 / √(2L). |
| scale | Multiply the unnormalized branch by a learned channel vector initialized to 0.02 / √(2L). |
| match | Initialize those vectors once from the first training batch. Each branch receives a scalar so its batch RMS after multiplication is 0.02 / √(2L). The gain then trains per channel. |
| strong, tiny | Use O and down sigma 0.02 / (2L) or 0.002 / √(2L), respectively. No post-branch operation. |
| fp32, suffix 32 | Keep the residual stream and branch addition in FP32 through the full stack. Prenorm and final norm feed BF16 to GEMMs. The branch gain, where present, is applied in FP32. |
| mx_sandwich32, bf16_sandwich32 | Combine the small sandwich gains and FP32 residual stream with V, O and down upgraded in the last four blocks. |

The [training loop](../../../benchmarks/train_nvfp4_tail.py) uses FP32 masters. Muon updates seven logical matrices per block, splitting Q/K/V and gate/up and leaving O and down separate. Use Nesterov momentum 0.95, five Newton–Schulz iterations and Torch's AdamW-matched learning rate. AdamW updates the tied embedding and vectors with β = (0.9, 0.95). Matrices have weight decay 0.1. All vectors have zero decay. Gain parameters are stored directly in FP32. Both optimizers warm up linearly from 1e−6 on update one to 3e−4 at update 100, then stay constant. Global gradient clipping uses threshold 1. Report pre-clip norms. Keep the effect of frequent clipping in mind when interpreting the initialization comparisons.

## Precision and checks

- Forward projections use fixed outer factors and dynamic 4/6 selection. Q/K stay NVFP4 when V is split. QKV backward remains one direct NVFP4 backward. Gate/up stays in the original NVFP4 CuTe epilogue. Upgraded down forwards reconstruct SiTU from the epilogue's saved BF16 gate/up pairs. This introduces BF16 preactivation rounding relative to the baseline's FP32 fused activation. Both high-precision arms use the same reconstruction. They retain the original packed NVFP4 activations and weights for the stochastic adjoint. This is a training-quality probe with additional preparation. No speed comparison is intended.
- The [tests](../../../tests/test_nvfp4_tail.py) verify that fixed incoming gradients produce identical operand gradients and RNG advance, including for both down replacements. The NVFP4 control inside the replacement matches the original forward. Another test compares a captured 50-update run with uncaptured updates through warmup and plateau, including final parameter hashes, held-out scores, residual statistics and RNG.
- Each checkpoint interval includes the native validation and a second readout using BF16 for all hidden linear and SiTU forwards, on the same learned weights. The second readout checks whether an advantage survives changing evaluation precision. Residual rules stay specific to each arm. No optimizer or training state is updated by validation.
- The [report](../../../benchmarks/report_nvfp4_tail.py) verifies source identity, device, training and validation hashes, paired matrix initialization where the output sigma is unchanged, final RNG, reporting cadence and initial common BF16 scores for precision-only changes. All runs use deterministic algorithms. Seeds 711 and 712 run on HOME RTX 5090 GPUs 0 and 1 respectively.
- At every evaluation, record residual, attention branch and SiTU branch RMS and maximum absolute value on the first validation batch. Record minimum, median, maximum and RMS of each trainable post-branch gain. Timing fields include occasional graph construction. These values are diagnostics, with no interleaved throughput comparison.

## Reproduction

Use the repository's Torch 2.15 and CuTe 4.9 environment from the repository root. The byte file is local at `training_data/tinystories-train-00000.byte_tokens.npy`. The screen includes 28 policies plus two [matched amplitude controls](../../../benchmarks/match_tail_scale.py) per seed. Use a fresh output directory.

```bash
out=$(mktemp -d)
arms="pre sandwich32 mx_sandwich32 bf16_sandwich32 mx_vod4 bf16_vod4"
for g in 0 1; do
  (
    set -e
    export CUDA_VISIBLE_DEVICES=$g CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4
    seed=$((711+g))
    python -m benchmarks.train_nvfp4_tail --out "$out/screen" --seeds "$seed"
    python -m benchmarks.match_tail_scale "$out/screen" "$seed"
    python -m benchmarks.train_nvfp4_tail --depth 16 --out "$out/deeper" --seeds "$seed" --arms $arms
  ) &
done
wait
python -m benchmarks.report_nvfp4_tail "$out/screen" --arms $(python -c 'from benchmarks.train_nvfp4_tail import SCREEN; print(*SCREEN, "match", "match32")')
python -m benchmarks.report_nvfp4_tail "$out/deeper" --arms $arms
for name in screen deeper; do
  python -m benchmarks.view_nvfp4_tail "$out/$name"
done
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m pytest -q tests/test_nvfp4_tail.py
```
