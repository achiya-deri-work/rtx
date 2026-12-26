# Complete training update clocks for the inline RNG study

Use the same TinyStories bytes, fixed seed 711, four-block decoder, 512 positions, H128 routed SiTU, H512 shared SiTU, clipping and exact Muon with AdamW on remaining parameters as each archived reference. Keep each reference's own router precision, gradient sharing, attention panels, evaluation mode and optimizer schedule. The three records give the full model settings and determine the required GPU UUID.

| Case | Device | Width | Experts | Top k | Tokens | Reference |
|---|---:|---:|---:|---:|---:|---|
| e64 | 1 | 1024 | 64 | 8 | 32,768 | [32K half panel](../../../../../../half/final64.json) |
| e128_32 | 1 | 768 | 128 | 4 | 32,768 | [32K control](../../guard1.json) |
| e128 | 0 | 768 | 128 | 4 | 65,536 | [64K control](../../guard0.json) |

Use Torch 2.15.0+cu132, CuTe DSL 4.9 and the two HOME RTX 5090s. The post-gradient pass applies only to the NVFP4 candidate. It retains the sign draws and original packed Inductor seeds. The rounding kernels reconstruct FP32 draws from the original logical indices. For routed SiTU all copies of one token retain the same dY scale draw. Each block must match all four operations. Compare with ordinary NVFP4 in one run and with genuine MXFP8 in another. The 32K E128 same-precision comparison is already in the [preceding study](../all_muon.json).

Each arm takes 12 setup steps and 512 measured updates. Interleave 32-step blocks in ABBABAAB, BAABABBA, BAABABBA, ABBABAAB order with four-second gaps. Reverse the labels on device 1. Require all 524 training losses, accuracies and gradient norms and all five validation checks to match the corresponding archived arm. Within same-precision pairs require exact model, optimizer and RNG equality at steps 12, 140, 268, 396 and 524.

The MXFP8 comparisons collect all three clocks in the same execution. Use event pairs around each graph replay. The full CUDA interval additionally includes input copies and metric clones. Verify that the 32 graph times, 31 gaps and both edges reconstruct the interval within 2 µs. The wall interval starts before RNG restoration and ends after stacking and copying metrics to the host. The run reads metrics once per 32 steps. Training data already resides on the device. Compilation, validation, printing, disk access and deliberate pauses are excluded. Phase events sample the last step of each interval. Compute median latency ratios over 16 interval means per arm. Keep p95 and p99 as descriptive statistics of these intervals.

From the repo root, set OUT to a fresh directory. Run each device's commands sequentially. Run the report after both finish.

```bash
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_VISIBLE_DEVICES=0
python -m benchmarks.compare_situ_seed_transfer e128 "$OUT/e128nv.json"
python -m benchmarks.compare_situ_seed_transfer e128 "$OUT/e128mx.json" --mx

export CUDA_VISIBLE_DEVICES=1
python -m benchmarks.compare_situ_seed_transfer e64 "$OUT/e64nv.json"
python -m benchmarks.compare_situ_seed_transfer e128_32 "$OUT/e128_32mx.json" --mx
python -m benchmarks.compare_situ_seed_transfer e64 "$OUT/e64mx.json" --mx

python -m benchmarks.report_situ_seed_transfer "$OUT"
```
