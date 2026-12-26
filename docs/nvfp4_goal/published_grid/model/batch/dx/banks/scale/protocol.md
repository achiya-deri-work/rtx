# E128 batch and depth controls

Use the [32K shared-input recipe](../README.md). Change the number of 512-token sequences or the number of decoder blocks. Keep D768, twelve D64 heads, a shared H512 SiTU branch, 128 routed H128 experts, top-4, five Sinkhorn steps, exact balance, BF16 SDPA and the same Muon solver. Each pair uses one RTX 5090, the same initialization, data, model shape and optimizer. Hold all projection, SiTU and optimizer schedules fixed across sizes. This measures how well the 32K schedules transfer. Other schedules may do better at 64K.

GPU 0 runs the four-block comparison at 64K against the archived four-block 32K control. GPU 1 compares four and eight blocks at 32K, with reversed timing labels. Eight blocks keep the model's depth-dependent residual initialization. Within each comparison the seed is 711. Each run uses 12 warmup steps then 512 timed steps per precision. The 16 observations per arm each average 32 complete update replays, including gradient clipping and optimizer. Use the four interleaved groups with four-second gaps in the [previous protocol](../protocol.md). The per-phase times on GPU 0 come from a separate capture after training. On GPU 1 both depth arms record events inside the original replay graph, sampled at the end of each block, avoiding a third graph pool. Both precision arms of every new run disable gradient tracking during validation.

The four-block GPU 0 comparison tests two router geometries on the same 65,536 by 128 score matrix. The original falls back to a 128-thread column selector and a streaming Sinkhorn output pass. The candidate gives each expert a 1,024-thread block. Each thread processes 64 ordered FP32 keys, keeping 40 in a register tensor and 24 in shared memory. Four eight-bit radix steps give the same order statistic. The eight Sinkhorn shards still use the original reduction order. Separate output tiles increase parallelism when applying the column shifts. The original comparison enabled this geometry in an isolated benchmark process. The integrated router now exposes it for wide selection with eight-shard cached transport. Reproduction explicitly selects the previous narrow and streaming fallback in the control. Each 64K run must match the other's full training history and validation for the same precision.

The isolated probe checks the order statistic against torch.topk, the initial assignment and loads, the full Sinkhorn history, final transport and its gradient against the existing path. Replay with random, tied and scaled scores. The column stage measures one selection, the assignment stage includes five rounds of dual pricing and the final top-k before quota repair, and the Sinkhorn stage includes forward and backward. Column time is already included in assignment. The raw timing helper calls the tall schedule nv. Both sides use FP32 routing.

## Reproduction

Use the original training corpus, runtime and GPU assignments from the repository root. Give OUT a fresh directory. Keep each GPU exclusive during its measurements.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
export CUDA_VISIBLE_DEVICES=0
python -m pytest -q tests/test_situ_h128_rotary.py
python -m benchmarks.compare_situ_h128_scale "$OUT/base.json" --tokens 65536
python -m benchmarks.probe_situ_h128_columns --timing "$OUT/columns.json"
python -m benchmarks.compare_situ_h128_scale "$OUT/long.json" --tokens 65536 --tall
export CUDA_VISIBLE_DEVICES=1
python -m benchmarks.compare_situ_h128_scale "$OUT/deep.json" --depth 8 --reverse
python -m benchmarks.compare_situ_h128_scale "$OUT/shallow.json" --reverse
CUDA_VISIBLE_DEVICES='' python -m benchmarks.report_situ_h128_scale "$OUT"
```

The report checks each step, data hashes and paired metadata. Timing quantiles describe 16 block means. Peak allocation is the high-water increase over allocated bytes before each arm's model setup. It includes warmup and graph capture, and excludes resident tokens and previously allocated arms. Actual device usage for the paired experiment can be much higher. At equal step count 64K consumes twice as much training data and uses a larger held-out tail. Endpoint scores only compare formats within a pair. A 524-step test cannot establish convergence.
