# D512 weight-gradient partitioning at 8K

Keep the unsplit projection control. Four-way split-K for SiTU down gained 0.22–0.29% across both optimizers, winning eight of eight groups. It changes the FP32 summation order, so it stays opt-in. The [paired gate](../situ_panels/README.md) and activation precision stayed fixed in every NVFP4 arm.

| dW schedule | [AdamW ms](dsplit0.json) | Speed vs MXFP8 | [Muon ms](dsplit1.json) | Speed vs MXFP8 |
|---|---:|---:|---:|---:|
| MXFP8 | 6.456 | 1.0000× | 8.163 | 1.0000× |
| NVFP4 unsplit | 4.927 | 1.3095× | 6.669 | 1.2236× |
| Split QKV and O | 4.928 | 1.3099× | 6.674 | 1.2232× |
| Split SiTU down | 4.918 | 1.3139× | 6.654 | 1.2264× |
| Split all three | 4.919 | 1.3123× | 6.672 | 1.2235× |

Seed 741, 524 updates per arm. Ratios are paired within four groups. The table shows pooled median wall times. Each arm completed all finite-state checks and consumed the same random draws. The MXFP8 and unsplit NVFP4 controls reproduced their respective archived histories. The split candidates have different training histories. This screen cannot establish convergence or qualify the 1.25× Muon target.

In the [isolated projection test](splits_proj0.json), QKV dX plus dW took 32.16 → 30.02 µs and O took 18.18 → 14.95 µs. The screen replayed the same packed operands in 16 shuffled windows of 32 graph calls. It excludes packing. The full graph comparison gave the projection split just four wins in eight groups against the unsplit control. Prefer the simpler schedule for this model. The SiTU choice came from the previous [32-trial search](../situ_panels/tune512.json).

The experimental projection tuner accepts `allow_split_k=True`. Only gradient searches and their complete-update checks can select split-K. Aligned tiles use 2, 4, 8 or 16 partitions with FP32 scratch, one final reduction and a single BF16 write. The initial proposals favor grids close to one wave. Forward and dX must match exactly with identical draws, and split dW must stay within 0.005 relative L2. Unsplit candidates retain exact checks. The option defaults to false and has a distinct tuning context when enabled.

Use the [HOME setup](../../../masked_e128/protocol.md) with the repository on PYTHONPATH and a fresh output folder. Run the following on the two corresponding idle 5090s.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.probe_projection_splits "$out/splits_proj0.json"
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.compare_dense_splits adamw "$out/dsplit0.json"
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.compare_dense_splits muon "$out/dsplit1.json"
```
