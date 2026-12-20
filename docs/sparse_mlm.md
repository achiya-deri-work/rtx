# SiTU and SwiGLU in a sparse 303M byte encoder

See also the [BF16, MXFP8 and NVFP4 study](sparse_precision.md) for the four-arm comparison.

[Paired metrics and layer probes](sparse_mlm.json.gz) · [Trainer](../benchmarks/train_sparse_mlm.py) · [Dashboard generator](../benchmarks/sparse_mlm_report.py)

| Activation | Validation bits | Accuracy | New docs bits | Accuracy | BF16 new docs bits | Median bytes/s | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| SwiGLU | 0.84391 | 82.710% | 0.59996 | 87.546% | 0.59966 | 223,067 | 6.07 |
| SiTU | 0.83420 | 82.976% | 0.60533 | 87.404% | 0.60482 | 226,213 | 6.07 |

At step 12,000, the mean of the eight layer maxima for the absolute gated product was 262.6 for SwiGLU and 74.9 for SiTU. The mean layer RMS was 3.65 and 2.39, respectively. These statistics describe a single fixed probe batch. The training comparison uses one matched seed, so small differences in loss do not establish a general winner.

![Training and activation curves](sparse_mlm.svg)

## Recipe

- Eight bidirectional blocks, D768, 12 heads of width 64, QK RMSNorm,
  RoPE, BF16 SDPA and tied byte embeddings. No shared expert. Every layer
  routes each position to four of 60 H256 experts. This activates 6.67%
  of routed weights. Counting all dense, router and embedding parameters
  gives 38,383,888 active out of 302,625,040 total.
- Each update uses 7,680 contiguous FineWeb bytes from one document.
  Attention sees fifteen 512-byte segments. A single balanced routing
  pool spans those segments with 512 assignments per expert. The
  BF16 router projection returns FP32. The router schedule is pinned.
- The two routed forward projections use NVFP4 amax with power-of-two
  outer factors. Their dX and dW GEMMs use MXFP8. FP32 activation
  arithmetic feeds a rounded BF16 product. Both arms save BF16
  preactivations, product and expert output. The experiment uses
  `rtx.nvfp4_routed_experts` with packed 2D AdamW parameters.
- SwiGLU multiplies SiLU of the gate by the up projection. SiTU computes
  `4 tanh(g/4) sigmoid(g) × 25 tanh(u/25)`. Backward differentiates both
  smooth caps. Neither changes routing arithmetic or the scale policy.
- Matrix initialization uses a normal distribution with std 0.02 truncated
  at two standard deviations. Attention output and expert down matrices
  use std 0.005 with the same truncation. Router projections start at
  std 0.01. AdamW uses FP32 masters and moments, betas 0.9/0.95, matrix
  decay 0.1 and gradient clip 1. Peak LR is 0.00035 after 750 steps.
  The final 20% of training anneals the LR and reduces the mask rate from
  30% to 15%. Training replaces selected bytes with masks, random bytes
  or the original value in proportions 80/10/10.
- Each arm trains for 12,000 updates, or 92.16M byte positions. Seed 841
  matches the initial weights, window order and masked stream hashes.
  Regular validation uses 36,790 fully hidden targets from 32 fixed
  windows across 19 documents. The final check excludes those documents
  and samples one segment from each of 420 other held-out documents.
  Fifteen documents share a routing pool in this second evaluation.
  Its BF16 run changes the expert projections at inference only.
- PyTorch 2.15.0+cu132, CuTe 4.9, fullgraph Inductor and manual CUDA
  graphs. Peak memory is the PyTorch allocator high-water mark after
  warmup. Training throughput includes data and AdamW, excludes evaluation
  and saving. Each activation ran on a separate 5090. Small speed gaps
  can reflect hardware differences. GPU telemetry began partway through
  training. The layer probes use the same held-out batch at each evaluation.
  Gradient RMS comes from the last training batch before evaluation.

## View and reproduce

Render the bundled metrics locally with Plotly. The resulting dashboard
works offline. It includes a layer selector, a step or byte axis, paired
validation deltas and training, router, activation, gradient, memory and
device curves.

```bash
python -m benchmarks.sparse_mlm_report docs/sparse_mlm.json.gz --render sparse.html
```

For new runs, start the two commands in separate terminals with idle
devices and the same corpus. Use a fresh output directory with ample
space for both checkpoint sets. The optional watcher can start after
both config files exist. It writes two offline W&B histories at completion.

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_sparse_mlm runs/pair swiglu
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.train_sparse_mlm runs/pair situ
python -m benchmarks.sparse_mlm_report runs/pair --watch --wandb
```

After both runs finish, evaluate the final checkpoints on an idle GPU
and refresh the dashboard with the separate document results.

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.eval_sparse_mlm runs/pair
python -m benchmarks.sparse_mlm_report runs/pair --archive pair.json.gz
```
