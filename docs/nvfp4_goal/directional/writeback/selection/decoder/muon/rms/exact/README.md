# Explicit RMS 0.2 for each routed Muon matrix

[Interactive validation curves](index.html) · [Study design](protocol.md) · [Paired differences and dispersion](summary.csv) · [Every validation checkpoint](scores.csv) · [Measured step sizes and singular values](../README.md)

## Two normalization rules

[Kimi K2 Algorithm 1](https://arxiv.org/html/2507.20534v1) uses the factor 0.2 × √max(m,n) after Newton–Schulz. This is the existing RTX study's rule. [Moonshot's earlier comparison, §3.1](https://arxiv.org/html/2502.16982v1#S3.SS1) also tested directly normalizing the update matrix. Both methods reported 2.789 validation loss there.

Here each routed gate, up and down uses its own BF16 direction D after five Newton–Schulz steps. The new rule applies 0.2 D / RMS(D), accumulating the RMS in FP32. A zero direction stays zero. Both arms multiply by the same 0.0003 learning rate, apply separate weight decay and update FP32 masters. The normalized direction has the same singular vector basis and relative singular values as D. It cannot suppress weak directions selectively.

We use a six-layer 49M decoder with 32 H128 experts, top four, D512, H512 shared SiTU, MXFP8 attention projections and BF16 attention. Only the routed experts use Muon. AdamW updates all other parameters. NVFP4 and MXFP8 refer to the routed experts in forward and backward. Each pool has a dedicated RTX 5090. The two pools consume different amounts of data. Compare the four arms within a pool.

## Quality

**Explicit normalization improved native validation loss at the endpoint in 12 of 12 paired comparisons.** The same count held over the late window with native and common BF16 evaluation. The 12 pairs share three seeds. Each row below averages those seeds at step 1,000.

| Tokens | Experts | Shape loss | Exact loss | Shape accuracy | Exact accuracy |
|---:|---|---:|---:|---:|---:|
| 4,096 | NVFP4 | 0.96172 | 0.95668 | 70.302% | 70.363% |
| 4,096 | MXFP8 | 0.95672 | 0.94910 | 70.423% | 70.603% |
| 8,192 | NVFP4 | 0.89888 | 0.89074 | 72.044% | 72.336% |
| 8,192 | MXFP8 | 0.89440 | 0.88237 | 72.248% | 72.512% |

Changes below are exact minus shape. Average steps 800, 900 and 1,000 per seed before pairing. Loss is in nats per byte with sample standard deviation of the paired changes. Accuracy differences use percentage points.

| Tokens | Experts | Late loss ± SD | Late accuracy | Common BF16 loss |
|---:|---|---:|---:|---:|
| 4,096 | NVFP4 | −0.00660 ± 0.00308 | +0.171 | −0.00684 |
| 4,096 | MXFP8 | −0.01085 ± 0.00462 | +0.280 | −0.01079 |
| 8,192 | NVFP4 | −0.00965 ± 0.00401 | +0.303 | −0.00974 |
| 8,192 | MXFP8 | −0.01475 ± 0.00105 | +0.383 | −0.01476 |

At 8K, NVFP4 with explicit RMS beat the previous MXFP8 control. The fair comparison normalizes both. The late NVFP4 loss gap grew from 0.00436 to 0.00945 and widened on all three seeds. At 4K it grew from 0.00487 to 0.00913. Evaluate exact RMS as an optimizer option for both precisions. The results leave a separate NVFP4 quality problem.

## Checks and scope

For the control, the split optimizer ran the shape rule on each card and reproduced 100 updates of seed 731 in each precision. All recorded training metrics, checkpoint states, routes, gradients, random generator and validation values matched exactly. The normalized run started from the same seed-specific weights and byte ordering. The first loss, accuracy and pre-clip norms matched the corresponding controls. The five measurement steps were 1, 10, 100, 500 and 1,000. The measurements subtract decay from the FP32 master change. All 34,560 measurements were within 1.8 × 10⁻¹⁰ of 0.00006.

The implementation uses a separate intermediate direction to measure learning. The [CuTe follow-up](../cute/README.md) reproduces all 12 trajectories and measures the optimized implementation. Increasing the effective step size is part of the intervention, especially early. The [shared scale comparison](../global/README.md) isolates the benefit of equalizing individual matrices at the same aggregate RMS. This study uses a fixed LR, one model and 1,000 updates. Longer training and other expert shapes can behave differently.

## Reproduction

Run on the same devices with Torch 2.15 CUDA 13.2 and the local TinyStories cache. The report also reads the archived compressed evidence when invoked without a path.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_situ_muon_exact "$out" --tokens 4096
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.train_situ_muon_exact "$out" --tokens 8192
python -m benchmarks.report_situ_muon_exact "$out" --verify-data
python -m benchmarks.plot_situ_muon_exact "$out"
```
