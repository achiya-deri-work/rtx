# Sparse MLM precision comparison

This extends the [303M activation study](sparse_mlm.md) with two SwiGLU
training baselines. It changes only the routed expert path. All arms use
the same BF16 attention, FP32 router result from a BF16 projection,
FP32 AdamW masters, initial tensors and masked byte batches within a seed.

| Run directory | Activation | Expert forward | Expert dX and dW | Training path |
|---|---|---|---|---|
| `bf16` | SwiGLU | BF16 | BF16 | PyTorch batched GEMMs and autograd |
| `mxfp8` | SwiGLU | MXFP8 | MXFP8 | RTX prepared, BF16 gate/up and expert output saves |
| `swiglu` | SwiGLU | NVFP4 | MXFP8 | RTX prepared, amax, BF16 intermediates |
| `situ` | SiTU | NVFP4 | MXFP8 | Same, with smooth caps and their derivatives |

The MXFP8 path stores its hidden product in MXFP8 and the NVFP4 path
retains the BF16 product for backward. The BF16 reference uses ordinary
gather and scatter autograd. Timing compares complete implementations
with their respective activation storage and reductions. GPU assignments
rotate across seeds. Each run covers 12,000 updates and 92,160,000
byte positions. For seed 841 the two original NVFP4 checkpoints and
measurements are reused. Subsequent seeds repeat all four runs.

## Three-seed results

20 December 2026 · RTX 5090 · Torch 2.15.0+cu132 · CuTe 4.9
· [Full metrics archive](sparse_precision.json.gz)

All twelve runs completed 12,000 updates. The validation set has 36,790
masked bytes. The 420-document holdout has 32,351. The table reports
mean bits per masked byte, with sample standard deviations for validation
and paired differences. Throughput is the average of each run's median
training rate after the first 100 updates, in thousands of bytes per second.

| Training path | Validation | Paired Δ vs BF16 | Holdout | Holdout BF16 replay | kB/s | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| BF16 SwiGLU | 0.83989 ± 0.01342 | — | 0.60963 | 0.60963 | 192.7 | 6.22 |
| MXFP8 SwiGLU | 0.84066 ± 0.01443 | +0.00077 ± 0.00723 | 0.60603 | 0.60616 | 222.5 | 6.02 |
| NVFP4 SwiGLU | 0.84282 ± 0.00936 | +0.00293 ± 0.00532 | 0.60647 | 0.60593 | 224.1 | 6.07 |
| NVFP4 SiTU | 0.83719 ± 0.01487 | −0.00270 ± 0.00827 | 0.60944 | 0.60933 | 224.7 | 6.07 |

MXFP8 increased throughput by 15.4% over the BF16 implementation and
used the least memory. The two NVFP4 paths ran within 1.1% of MXFP8.
The paired differences in validation loss changed sign across seeds for
every low-precision arm. SiTU had the lowest mean validation loss and
MXFP8 the lowest mean holdout loss. These results support keeping MXFP8
as the default. They leave the ordering of quality unsettled.

SiTU consistently limited large gated products. Averaging the maximum
absolute product in each layer across eight layers and three final probes
gave 74.6 for NVFP4 SiTU versus 277.9 for NVFP4 SwiGLU. Mean layer RMS
fell from 3.55 to 2.34. The probes use a fixed validation batch.

Rebuild the self-contained dashboard from the archived measurements with
Plotly installed.

```bash
python -m benchmarks.sparse_mlm_report docs/sparse_precision.json.gz --render comparison.html
```

For a breakdown of the trained step, see the [NVFP4 MoE profile](sparse_moe_profile.md).

## Read the dashboard

`index.html` contains the curves and layer probes. The seed selector
switches between individual traces and the mean of seeds with all four
checkpoints scored. Summary cards show each arm's own latest evaluation.
The validation comparison table uses the latest update shared by all
four arms. Deltas use BF16 SwiGLU as reference. Across seeds the table
shows sample standard deviations, including the standard deviation of
matched within-seed differences. Three seeds can reveal instabilities
and reversals. They provide limited evidence about small quality gaps.

The second evaluation uses the same 420 unseen documents and 32,351
targets across runs. It replays the final weights in their native
expert format and with BF16 expert projections. This separates the
effect of changing precision at inference from changing it during training.
In the BF16 arm native evaluation already uses BF16 projections.
Neither replay changes the activation. Only compare results within
the same split.

`scores.json` includes per-seed metrics, paired deltas and sample
standard deviations. `results.json.gz` holds the completed comparison
including the per-layer histories. GPU telemetry is sampled periodically
starting when the watcher attaches. It is available per seed. Peak GiB
is allocated training memory from PyTorch after warmup.

## Reproduce

Use the same input corpus as the activation study. Each training process
runs on a single GPU. Set CUDA_VISIBLE_DEVICES to an idle SM120 device.
Use a fresh root directory. For example, this runs the matrix serially.

```bash
export CUDA_VISIBLE_DEVICES=0
for seed in 841 842 843; do
  for arm in bf16 mxfp8 swiglu situ; do
    python -m benchmarks.train_sparse_mlm "study/$seed" "$arm" --seed "$seed" &&
    python -m benchmarks.eval_sparse_mlm "study/$seed" --arm "$arm" || exit 1
  done
done
```

After the first configuration appears, start the watcher in a separate
terminal with Plotly and optionally W&B installed. It verifies the corpus,
architecture, optimizer and evaluation identities, initial parameters and
masked stream checkpoints. Offline W&B histories are created at completion.
Omit `--watch` to generate a single snapshot. Omit `--wandb` to skip
offline tracking.

```bash
python -m benchmarks.sparse_precision_report study --watch --wandb
python -m benchmarks.sparse_mlm_report study/results.json.gz --render comparison.html
```
