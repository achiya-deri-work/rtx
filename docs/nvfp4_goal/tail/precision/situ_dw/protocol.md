# Training with a BF16 reference for SiTU weight gradients

The [stepwise replay](../step_loss/README.md) identified the SiTU weight gradient as a candidate. The primary comparison here is the late five-evaluation native loss versus the original all-NVFP4 linear recipe. The separate MXFP8 reference uses the same head-wise optimizer. Calculate the paired change for each of the four seeds. Report the mean, the two-sided 95% Student interval with three degrees of freedom and the number of seeds with lower loss. Repeat on common BF16 scores and show accuracy, clipping and the original frozen endpoint checks. Earlier windows are exploratory.

Use the [head-wise study](../head_muon/protocol.md) on the same boards. The four runs each receive the same 12.288M targets as their paired controls. Common BF16 and native scores use the last 65,536 validation targets, disjoint from the intermediate probes. The choice to test this intervention came from probing the same training seeds, so this is a follow-up within that study.

The SiTU layer computes its usual NVFP4 output, saves the usual state and executes the original backward including the stochastic draws. Additionally, at the same BF16 inputs and incoming derivative, recompute the local SiTU operation in BF16 with FP32 nonlinearities. Return its gate, up and down weight gradients in place of the corresponding NVFP4 gradients. Preserve the original input gradient. Every projection and all other policies stay fixed. The comparison includes the effect of different saved preactivations, the nonlinear derivative and operand quantization.

The implementation intentionally duplicates work. Some jobs shared their GPU during part of the diagnostic. Elapsed time and peak allocation in the raw data are unsuitable for comparing production implementations. No public training policy changes.

```bash
export OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m pytest -q tests/test_tail_loss_products.py
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.tail_situ_dw --shard 0 &
a=$!
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.tail_situ_dw --shard 1 &
b=$!
wait "$a" && wait "$b" || exit 1
python -m benchmarks.report_tail_situ_dw
python -m benchmarks.view_tail_step_loss
```

The follow-up on [individual gradients](../step_loss/parts/README.md) reuses the snapshots from the single-step experiment. It changes only gate/up dW, only down dW, or both using a recomputed MXFP8 SiTU sublayer. It requires both the original NVFP4 and BF16 dW control measurements to reproduce exactly.
