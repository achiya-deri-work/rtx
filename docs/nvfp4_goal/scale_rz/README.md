# E32 incoming gradients and scale arithmetic

Keep the current schedules. Six ways to start the scale reductions on separate streams reproduced the updates but none reduced backward time in the [screen](screens.csv). Replacing integer scale construction with directed multiplication helped 4K backward in 13 of 16 groups, with less than 0.1% change in the overall update ratio on either GPU. At 8K it failed to improve backward consistently and lost 1.07% on complete updates on GPU 1. The optimizer interval there rose from 129.81 to 133.19 µs despite unchanged AdamW math.

| Local tokens | GPU | Backward change | Update change | F / MX | B / MX | Update / MX |
|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 0 | +0.59% | +0.06% | 1.467× | 1.213× | 1.126× |
| 4096 | 1 | +0.51% | +0.09% | 1.476× | 1.177× | 1.120× |
| 8192 | 0 | −0.04% | +0.04% | 1.469× | 1.440× | 1.243× |
| 8192 | 1 | −0.09% | −1.07% | 1.431× | 1.463× | 1.224× |

Changes are throughput against the direct-max derivative with integer scales. Both schedules use optimizer-prepared operands. The comparison includes assigned experts, clipping and AdamW, with no router or shared expert. The [paired timing table](timing.csv) gives each construction order separately. The [aggregate](balanced.csv) uses a geometric mean across the two orders.

The [directed multiply](../../../benchmarks/situ_scale_rz.py) uses the next FP32 number above 1/6, rounds the product toward zero, flushes subnormals and masks the low 19 bits. The result matched the integer helper and a literal correctly rounded division for all nonnegative finite FP32 bit patterns on [GPU 0](exact0.json) and [GPU 1](exact1.json). Positive infinity was checked separately. The [compiled runs](protocol.md) applied this to scatter, token packing and the paired derivative. Both GPUs verified three changing updates and exact reference state at group boundaries.

Rebuild the tables with `python -P -m benchmarks.report_situ_scale_rz` in the project environment. To repeat, run `benchmarks.situ_scale_rz`, `benchmarks.screen_situ_incoming`, `benchmarks.screen_situ_scale_rz` and `benchmarks.compare_situ_scale_rz` as Python modules on each GPU with the environment in the [E32 reproduction script](../directional/writeback/transfer/finish/backward/gate/floor/adjoint/reproduce.sh). Supply paths exactG.json, splitG.json, mulG.json and the containing directory respectively, replacing G with the GPU index. On GPU 1 add `--reverse` to the screens and comparison and `--large` to the screens. The older E32 archive pins the pre-handoff GEMM. Apply [this patch](../projection_direct/handoff/before_handoff.patch) with git apply in a disposable copy only when verifying those older results.
