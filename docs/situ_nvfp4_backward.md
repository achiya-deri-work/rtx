# SiTU with NVFP4 forward and backward on RTX 5090

The first full NVFP4 backward is **slower than MXFP8 backward on every tested dense shape**. Keep the normal MXFP8 adjoints. The experimental path is useful for isolating estimator bias and testing whether a cheaper quantizer can replace part of the work.

[CUDA timings and raw numerical measurements](situ_nvfp4_backward.json) · [Implementation](../rtx/experimental_ms_eden_mlp.py) · [Existing SiTU layer](nvfp4_mlp.md)

## What the three supplied PDFs establish

### Quartet II

[Panferov et al., version 2](https://arxiv.org/abs/2601.22813v2), sections 3–5, Figure 3 and Appendix A. Forward and backward have different goals. Forward uses round-to-nearest E2M1 with native 1×16 E4M3 scales and two candidate grids, amax/4 and amax/6. Choose by reconstruction error, with representable scale rounding included. The paper's Gaussian MSE × 1,000 is 9.0 for native nearest, 7.6 with grid selection and 12.4 for either square variant. Square scales make transposition easier but the authors observed worse representation quality.

For a linear layer with weight [O,K], the two gradient products contract over **different axes**. For dX, rotate the O columns of G and Wᵀ together. For dW, rotate the M token columns of Gᵀ and Xᵀ together. An orthogonal transformation cancels in each unquantized product. A single rotated copy of G cannot serve both. The same applies independently to the two SiTU projections. Figure 3 starts Wᵀ and Xᵀ from decoded forward payloads. Using original BF16 sources changes the gradient target and the memory lifetime.

For each 16-value block of the rotated vector u, choose nearest E2M1 codes v. Before rounding the corrected scale, the decoded vector is v times

    s* = (u · u) / (u · v).

This makes the error orthogonal to u when the denominator is nonzero. With global decode factor F, stochastically round s*/F to E4M3. In range, this preserves the corrected scale in expectation. It does not preserve norm. Before scale rounding, the squared relative error is tan² of the angle between u and v. A least-squares scale would minimize immediate error but shrink the projection along u. Table 1 finds MSE × 1,000 of 9.4 for MS-EDEN versus 23.5 for per-element stochastic rounding. Those numbers concern one Gaussian operand, not a product of two noisy operands or a multilayer gradient.

The paper's finite implementation uses a shared RHT-128 sign pattern across groups within an operand pair, refreshes patterns across microbatches, and makes compromises for underflowing scales. Finite signed Hadamard transforms lack the full symmetry of uniform random rotations. The two operands also share the transform, so marginal accuracy alone cannot eliminate correlated product error. Appendix A tests fixed examples with repeated randomness on pretrained Llama attention gradients. Under independent draws with a fixed target, mean squared error of the average equals squared bias plus variance divided by draw count. A clean 1/B slope is evidence over that range. The paper warns against choosing the lower observed error **after** two stochastic roundings, since conditioning on the outcome can bias the estimator.

Section 7 avoids reading and rotating the source twice by preparing codes and extended scales, then aligning only scales after a global reduction. Table 2 counts 13.5 versus 11 bits per value for its packed-source case. The prose describes E8M3 temporary scales. RTX uses E8M4 truncation in the producer, stores the corrected scale in BF16 and takes its maximum for final range alignment. See [producer and finalizer](../rtx/kernels/nvfp4_posthoc.py) and [independent oracle](../benchmarks/reference_ms_eden.py). Algorithm 1's initial 256 headroom and the post-hoc maximum of corrected scales are distinct implementations.

Sections 6–7 and Appendices B–D matter for transfer. The C4 studies used Llama-like models of 30–200M parameters with AdamW. The larger Nanochat experiments used Muon and squared ReLU, with pretraining BPB gaps of 1.26% and 1.44% relative to BF16 at 560M and 1.9B. They disabled quantized backward during post-training. Their 5090 linear speedups use BF16 as denominator, 16,384 tokens, widths starting at 2,048 and externally provided maxima. The 1.1B full-model measurement used BF16 masters, 8,192 tokens and fused QKV, going from 28k to 52k tokens/s. Table 7 reports 10,212 µs for gradient quantization, 3,532 for requantization and 1,036 for scale fixup against 22,013 for backward FP4 GEMMs. That already puts substantial time in preparation on larger projections.

### What Matters for NVFP4 Training?

[Agrusa et al., version 1](https://arxiv.org/abs/2610.24343v1), Table 1, Figures 1–4 and Appendix A. These are hybrid Mamba–Transformer models. The sparse model uses 128 routed experts, top-6 and two shared experts. Both use AdamW, warmup–stable–decay and length 8,192. The reported batches are 3,072 and 768 for sparse and dense. The final 15% of layers stayed BF16 in the trillion-token comparisons.

| Operand in a linear layer | Quartet II | Mosaic | RTX experiment |
|---|---|---|---|
| X and W | 1×16 nearest with 4/6 | 1×16 nearest with 4/6 | Regional outer scales, amax for timing and 4/6 for concentration |
| G and Gᵀ | MS-EDEN | MS-EDEN | MS-EDEN |
| Wᵀ and Xᵀ | MS-EDEN | 4/6 | MS-EDEN on original BF16 sources |
| Both backward contraction axes | Paired RHT-128 | Paired RHT-128 | Paired RHT-128 with fresh signs and scale draws |

The largest incremental gain in the cumulative study changed two things together, gradient MS-EDEN and 4/6 for the remaining backward operands. Figure 3 separates these. With the BF16 tail, the four backward choices were hard to distinguish. With every layer quantized, gradient-only EDEN plus 4/6 partners led by a small margin. The authors also mention 0.028 percentage points from additional randomness in a separate optimizer setup. This was outside the main runs. The timing benefit of skipping partner correction is unknown because 4/6 has its own cost and both partners still need rotations.

At 1T tokens the relative training loss gaps to BF16 were below 1.2% dense and 0.81% sparse, improvements of 0.24 and 0.36 percentage points over NVIDIA ’25. These exceeded the ranges of three baseline repetitions. Most downstream differences stayed within the authors' noise reference. The dense all-quantized run diverged beyond 300B tokens, and some rankings changed past 150B. Neither a universal BF16 percentage nor a SiTU or Muon result follows from those runs. The paper supplies no matched RTX throughput comparison.

### Local SiTU discussion

The supplied `papers/NVFP4-SiTU.pdf` is a research conversation. Pages 1–15 discuss scale selection and propose choosing between two EDEN-corrected directions by maximizing (u·v)²/(v·v). This minimizes pre-rounding angular error. The conditional scale variance term is F²‖v‖²(s−lo)(hi−s) for s=s*/F and adjacent E4M3 endpoints. That term can alter the ranking. This same-block combination is a hypothesis distinct from Mosaic's division by operand. Neither paper validates that combination.

Pages 15–21 report earlier activation maxima dropping from 262.6 to 74.9 and RMS from 3.65 to 2.39. Those observations need a matched BF16 SiTU control and block-level measurements to attribute a quantization benefit. For t=tanh(g/4), v=tanh(u/25), p=sigmoid(g) and incoming gradient δ, the actual SiTU product and gradients are

    H  = 4 t p · 25 v
    dG = δ · 25 v · p · [(1 − t²) + 4 t (1 − p)]
    dU = δ · 4 t p · (1 − v²).

The sigmoid sees the original gate. The product is bounded by 100, while δ and the input to each projection remain unbounded. A gate at 8 with small up values retains roughly 7% of the SwiGLU gate derivative and 48% of its up derivative. Saturation changes which tokens influence the update. Pages 22–27 argue for measuring the gate and up separately after the optimizer. An ideal polar update ignores uniform gain but can rotate under feature-dependent perturbations. Finite Newton–Schulz and momentum change this further. The synthetic first-step check below isolates one part of that issue.

## What ran

```python
from rtx.experimental_ms_eden_mlp import forward_config, ms_eden_mlp

cfg = forward_config(down_weight.shape[-1], four_over_six=True)
y = ms_eden_mlp(x, gate_up_weight, down_weight, config=cfg)
```

This standalone dense function accepts contiguous BF16 X [..., K], gate/up [2H, K] and down [O, H]. Flattened M, K, H and O must be positive multiples of 128 and pass the existing SiTU schedule checks. The BF16 hidden is recomputed in backward. Both forward projections, gate recomputation and four gradient products use NVFP4, with FP32 accumulators. The activation and its derivative use FP32. Each requested contraction draws its own signs and independent rounding samples in the traceable backward. The fixed-width fast path for the down projection switches to CTA ownership above H=2048 because the register-cached default exceeds the per-thread input limit. No norm, optimizer or residual operation is included. The normal NVFP4MLP and routed MoE precision contracts are unchanged.

### Matched CUDA graph timing

One RTX 5090, Torch 2.15.0+cu132, CuTe DSL 4.9, 23 December 2026. Both arms use the same regional amax NVFP4 forward, BF16 hidden and recomputation. The normal layer's default packed MXFP8 hidden would change the comparison. Initial schedules only. Times in ms are medians of 16 samples per arm over ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps. Timing includes fresh randomness, packing, GEMMs and the SiTU derivative. Compilation, optimizer and training data are excluded.

| M × K × H, O=K | MXFP8 backward, F / B / joint | NVFP4 backward, F / B / joint | Joint speed relative to MXFP8 backward |
|---|---:|---:|---:|
| 2048 × 512 × 1024 | 0.054 / 0.098 / 0.152 | 0.054 / 0.279 / 0.331 | 0.460× |
| 8192 × 768 × 1536 | 0.231 / 0.539 / 0.770 | 0.232 / 1.338 / 1.570 | 0.490× |
| 8192 × 1024 × 2560 | 0.337 / 0.944 / 1.281 | 0.346 / 2.263 / 2.608 | 0.491× |

Each pair produced identical outputs on four synthetic inputs. A replay with unchanged inputs produced different FP4 input gradients as expected. This establishes the performance of the current composition only. It does not allocate the slowdown to individual kernels.

### Repeated backward experiment

Shape M=2048, K=O=768, H=256, three seeds 711–713. Both forward GEMMs use 4/6 with regional outer scale headroom. X is initially Gaussian, weights have standard deviation 0.02 and incoming gradients 0.01. The stress case multiplies every 32nd input row by 12. About 1.72% of stressed gates had |g|>4 and only 0.00045% of up values had |u|>25. Ordinary inputs barely activate the caps. This cannot establish the SiTU advantage over SwiGLU.

Each series repeats backward on exactly one fixed batch and set of weights. The reference uses independent Torch quantization for forward, analytical SiTU derivatives, BF16 intermediate boundaries and FP32 straight-through products. Each percentage is the square root of mean normalized squared error over the three seeds. Draw counts describe an estimator diagnostic, **not larger training batches**.

| Inputs | Backward | dX | Gate dW | Up dW | Down dW |
|---|---|---:|---:|---:|---:|
| Ordinary | MXFP8 | 5.35% | 5.36% | 5.33% | 3.80% |
| Ordinary | FP4, 1 draw | 19.48% | 19.49% | 19.50% | 13.75% |
| Ordinary | FP4, 16 draws | 4.89% | 4.90% | 4.90% | 3.48% |
| Ordinary | FP4, 1024 draws | 0.77% | 0.78% | 0.75% | 0.71% |
| Periodic outliers | MXFP8 | 5.44% | 5.53% | 5.34% | 3.85% |
| Periodic outliers | FP4, 1 draw | 19.51% | 14.24% | 14.51% | 11.99% |
| Periodic outliers | FP4, 16 draws | 4.95% | 3.85% | 3.64% | 3.79% |
| Periodic outliers | FP4, 1024 draws | 1.22% | 1.65% | 0.83% | 2.43% |

The two upstream gradients compound two low-precision contractions. The simple independent-noise estimate using the paper's 0.0094 single-operand MSE is √(1.0094²−1) ≈ 13.7% after one product and √(1.0094⁴−1) ≈ 19.5% after two. The ordinary-input results are consistent with this approximation. It assumes comparable operand statistics and ignores correlations, saturation and rounding between stages.

Using separate five-step FP32 Newton–Schulz updates with zero prior momentum, one-draw gate update cosine was 0.9722 ordinary and 0.9471 stressed. Gate gradient error decreased under stress while update alignment worsened. Relative squared projection error ‖X(ΔŴ−ΔW)ᵀ‖²/‖XΔWᵀ‖² was 5.24% and 3.57% respectively. This measures the linear projection on the same inputs, before the SiTU Jacobian. The two metrics weight directions differently. Neither is a trained momentum or held-out comparison.

### Two checks on the residual error

1. **Reference and order.** Recompute down dW directly against the actual fused BF16 hidden and FP32 product. The independent reference differed by 0.70–0.92% on stressed data. Even with that discrepancy removed, mean relative error at 1,024 draws was 2.29% in original order, 3.11% after one fixed global permutation and 2.97% for fresh within-group permutations. A fresh global permutation of both operands each draw reduced it to 0.84%, while raising one-draw error from 11.93% to 12.94%. Token order changes the groups in the RHT. This stress test suggests group composition matters. It cannot justify adding a global shuffle to a performance path.
2. **Partner precision.** A Torch simulation keeps the same RHT and MS-EDEN gradient, varying only the down dW activation partner. It uses the RTX E8M4 post-hoc oracle for MS-EDEN and one FP32 outer factor for deterministic partner quantization. The table reports root mean normalized squared error relative to the original BF16 operand, measured over 64 draws and three seeds. This is a controlled operand ablation, not a reproduction of Mosaic training or a CUDA timing.

| Partner policy | Ordinary, one draw | Ordinary, mean of 64 | Stressed, one draw | Stressed, mean of 64 |
|---|---:|---:|---:|---:|
| MS-EDEN | 13.74% | 1.72% | 11.96% | 2.70% |
| Nearest amax | 13.59% | 1.76% | 13.56% | 5.72% |
| Nearest 4/6 | 13.00% | 1.66% | 12.08% | 3.64% |

With a decoded forward operand and both sides using MS-EDEN, ordinary 64-draw error was 1.72% against its own decoded target but 8.80% against the original BF16 target. Keeping the target fixed is essential when evaluating saved tensors.

## Reproduction and next decision

Run each script on a free SM120 device from the repository root. The checked-in JSON combines the four result files. The widest timing row was run separately after selecting the legal CTA schedule.

```bash
python -m benchmarks.compare_situ_backward dense.json
python -m benchmarks.situ_gradient_concentration concentration.json
python -m benchmarks.situ_token_order order.json
python -m benchmarks.situ_operand_study operands.json
python -m pytest -q tests/test_situ_ms_eden.py tests/test_experimental_ms_eden.py::test_schema_fake_and_fullgraph
```

The next performance test should isolate both gradient preparations, RNG, scale finalization and GEMM on the same shapes. Rotate both partners and compare gradient-only correction with full correction. For training quality use matched SiTU and SwiGLU BF16 controls, identical data, masks, weights and optimizer states, then compare per-expert gate/up updates and common-precision validation. Keep late-layer precision explicit. No long training, true grouped FP4 backward or speedup over MXFP8 is claimed here.
