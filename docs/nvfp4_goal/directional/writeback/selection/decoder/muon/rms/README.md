# How big are expert Muon updates?

[Matching the initial relative steps](relative/README.md) by lowering the routed down LR hurt both precisions in every paired E32 comparison. [Explore the learning curves](relative/index.html) or [compare direction cosines](alignment/README.md).

[Shape-adjusted trajectories](summary.csv) · [First-step spectra](spectrum.csv) · [Exact 0.2 comparison](exact/README.md) · [Matched total RMS](global/README.md) · [Parent experiment](../README.md)

## Shape rule and measured values

The E32 model uses the same shape-adjusted learning rate for every logical matrix in the expert banks. After five Newton–Schulz steps, the optimizer applies the BF16 direction to FP32 masters at LR × 0.2 × √512. Decoupled weight decay has its own coefficient. The physical gate/up tensor represents two 128 × 512 matrices per expert. Down is 512 × 128. The 32 experts are independent in each of six blocks. Neither expert count nor token count enters the LR multiplier. The shared branch uses AdamW.

For an ideal full-rank polar factor of shape m × n the squared Frobenius norm is min(m,n), so entrywise RMS is 1/√max(m,n). The shape factor cancels this dependence. The five-step polynomial can produce a different norm, especially on concentrated gradients. Moonshot's [Muon paper, §3.1](https://arxiv.org/html/2502.16982v1#S3.SS1) evaluates both shape scaling and explicit normalization. Both recorded validation loss 2.789 in that comparison.

Each entry below is the mean of 192 per-expert RMS values. We subtract the decayed previous FP32 master from the new master. The nominal target is 60 × 10⁻⁶ at LR 0.0003. The last two columns divide each update RMS by its own pre-step weight RMS before averaging. These are measurements from seed 731 at 8,192 tokens per update. The [table](summary.csv) includes 4K, steps 10 and 500, spreads, and actual steps including decay.

| Precision | Step | Gate × 10⁻⁶ | Up × 10⁻⁶ | Down × 10⁻⁶ | Gate relative | Down relative |
|---|---:|---:|---:|---:|---:|---:|
| NVFP4 | 1 | 28.72 | 28.63 | 27.51 | 0.163% | 0.542% |
| MXFP8 | 1 | 19.87 | 19.83 | 20.73 | 0.113% | 0.408% |
| NVFP4 | 100 | 49.03 | 49.16 | 47.20 | 0.276% | 0.847% |
| MXFP8 | 100 | 41.92 | 41.98 | 42.47 | 0.237% | 0.767% |
| NVFP4 | 1,000 | 54.33 | 54.49 | 54.32 | 0.250% | 0.431% |
| MXFP8 | 1,000 | 53.73 | 53.82 | 53.11 | 0.246% | 0.415% |

Down begins at RMS 0.00508 versus 0.01759 for gate and up due to residual initialization divided by √12. An exact 0.2 update RMS before LR would give a first relative step near 1.18% for down and 0.34% for gate. Matching absolute RMS leaves this difference intact.

## What changes the first step?

At each pool size and on each of seeds 731–733 we held the first NVFP4 training batch, per-layer activations, current weights, routes and incoming gradient fixed. We computed two local backward paths with their own saved operands. We then applied each resulting pair of gradients with both independently reset optimizer graphs. **The FP32 masters matched bit for bit for the same gradients.** This local comparison differs from the two native training trajectories above.

At 8K the mean actual gate step across seeds was 29.20 × 10⁻⁶ for the NVFP4 gradients and 20.14 × 10⁻⁶ for MXFP8. The CPU double-precision polynomial on each normalized gradient spectrum predicts 28.74 and 19.30 × 10⁻⁶. The smaller singular directions outside the leading 16 carried 0.0132% versus 0.0054% of squared gradient energy. Applying the five scalar polynomial iterations to these same directions raises their share to 44.8% versus 20.1% of predicted update energy. This explains much of the magnitude difference. It does not identify how much of that energy is useful signal. A scalar normalization leaves the relative energy per direction unchanged.

The [measurement](../../../../../../../../benchmarks/measure_situ_muon_rms.py) reproduced the full parent trajectories, including checkpoint hashes. The [swap probe](../../../../../../../../benchmarks/probe_situ_muon_spectrum.py) verifies each initial prediction and NVFP4 block gradient norm before recording the comparison. Both scripts take an output directory and `--tokens 4096` on GPU 0 or `--tokens 8192` on GPU 1. Use Torch 2.15 CUDA 13.2 with `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Regenerate both tables using `python -m benchmarks.report_situ_muon_rms`.
