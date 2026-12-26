# Dense decoder training throughput on HOME

**Width matters.** With BF16 attention and genuine MXFP8 versus NVFP4 hidden linears in both directions, the wider decoder clears 1.30× with AdamW at 16K and Muon at 32K. The original D512 model still misses. Timing includes fresh inputs, forward, loss, backward, FP32 masters, clipping, optimizer, refresh and metrics. Compilation, validation and checkpoint I/O are separate.

[Protocol and commands](protocol.md) · [Paired timing distributions](timings.csv) · [Phase costs and numerical checks](phases.csv) · [Sustained measurements](sustained.csv) · [Optimizer trials](lt.csv) · [Training validation](training.csv) · [Development profile](screens/README.md) · [QKV without a saved BF16 copy](prenorm/README.md) · [Both prenorms and sustained validation](situ_norm/README.md) · [Retuned fused training](thorough/README.md)

## Paired updates

The baseline and candidate each receive 11 layer schedule trials. Both run the same fused normalization and rotary implementation, BF16 causal SDPA, optimizer and update graphs. Use the median of four interleaved group ratios. A pass requires at least 1.30× in every group. F+B uses phase medians and excludes the optimizer. D512 uses 16 layers and H1280. D1024 uses 8 layers and H2560. Each layer has 64-wide heads. The rows below use the batched head update with Torch matrix products.

| Width | Optimizer | Targets per update | GPU 0 | GPU 1 | GPU 1 F+B | GPU 1 MXFP8 → NVFP4 ms |
|---:|---|---:|---:|---:|---:|---:|
| 512 | Muon | 8,192 | 1.179× | 1.180× | 1.308× | 23.31 → 19.76 |
| 512 | Muon | 16,384 | 1.219× | 1.220× | 1.303× | 37.39 → 30.65 |
| 512 | Muon | 32,768 | 1.213× | 1.206× | 1.242× | 69.43 → 57.57 |
| 512 | AdamW | 8,192 | 1.273× | 1.269× | 1.309× | 16.71 → 13.16 |
| 1024 | Muon | 16,384 | 1.276× | 1.275× | 1.444× | 53.89 → 42.28 |
| 1024 | Muon | 32,768 | **1.323×** | **1.316×** | 1.415× | 93.95 → 71.39 |
| 1024 | AdamW | 16,384 | **1.391×** | **1.387×** | 1.443× | 40.76 → 29.37 |

At 8K D512 the [original implementation](../timings.csv) managed 1.083× on both cards. On GPU 1 its NVFP4 update took 37.49 ms and MXFP8 took 40.63 ms. Both improved substantially. These historical comparisons use the same optimizer and batch but different timing harnesses. The original already used CUDA Graphs.

### Sustained throughput

On GPU 1, [512 timed updates per precision](sustained.csv) with a fresh schedule search confirmed both wider cases. Each sample covers 32 updates. The five untimed initial updates and all timed updates use a constant LR of 0.0003. Each run ends with eight disjoint held-out batches. These readouts are a single early checkpoint per arm. They cannot establish convergence or equal time to quality.

| Width 1024 | MXFP8 tokens/s | NVFP4 tokens/s | Speed | Minimum group | Loss MXFP8 → NVFP4 | Accuracy MXFP8 → NVFP4 |
|---|---:|---:|---:|---:|---:|---:|
| [AdamW, 16K](sustained/d1024-a16-1.json) | 397,540 | 556,670 | 1.401× | 1.400× | 1.05634 → 1.05800 | 67.437% → 67.303% |
| [Muon, 32K](sustained/d1024-m32-1.json) | 346,675 | 458,429 | 1.322× | 1.319× | 0.73103 → 0.74910 | 77.192% → 76.656% |

## What changed

- [Layer selection and compiled regions](../../../../../../benchmarks/tail_fast_layers.py) screen complete forward and backward schedules for QKV, O and SiTU. The compiler sees the RMSNorm expression as one function. Both inputs to QKV and gate/up still materialize in BF16. The consumer packs operands. The term prequant in the MXFP8 schedule means packing before the matrix multiply.
- [CuTe QK normalization and RoPE](../../../../../../benchmarks/tail_fast_rope.py) reads projected QKV directly, uses FP32 inverse RMS and compact FP32 rotary tables, and leaves V as a view. The backward packs dQ, dK and dV together. This fusion comes **after** QKV. Independent dropout-free causal SDPA reads the prepared tensors.
- [Batched per-head Muon](../../../../../../benchmarks/tail_fast_muon.py) replaces hundreds of separate norm reductions and additions. A second [cuBLASLt experiment](../../../../../../benchmarks/profile_tail_lt.py) reuses selected layer schedules and tunes exact matrix products with independent residual and destination pointers. GPU 1 D512 at 8K dropped from 7.40 to 5.00 ms in the optimizer. Both arms matched all 53 score triples, optimizer state, weights, random stream and the ten additional instrumented updates. The full step went to 20.85 ms MXFP8 and 17.31 ms NVFP4 (1.205×). At D1024 it reached 1.277× at 16K and 1.317× at 32K.
- [Training replay](../../../../../../benchmarks/profile_tail_fast.py) captures the complete step in a CUDA Graph. The table uses partial Torch compilation. Capturing optimizer kernels lets replay avoid Python dispatch while keeping the stochastic quantization code outside Inductor.

## Full-model Torch compilation

The [fullgraph driver](../../../../../../benchmarks/profile_tail_fullgraph.py) compiles the entire decoder, loss and accuracy together, with AOTAutograd backward. Clipping, optimizer and refresh stay in the outer CUDA Graph. The [protocol](protocol.md) describes the scoped fix for duplicate random draws. This uses the previous tuning winners and BF16 prenorm outputs. See [full-model timings](compiled.csv) and [full-model plus cuBLASLt timings](compiled_lt.csv).

| Muon workload | Fullgraph MXFP8 → NVFP4 | Ratio | Fullgraph + cuBLASLt MXFP8 → NVFP4 | Ratio |
|---|---:|---:|---:|---:|
| D512, 8K, GPU 1 | 22.73 → 19.38 ms | 1.173× | 20.36 → 17.00 ms | 1.198× |
| D1024, 32K, GPU 0 | 97.92 → 75.37 ms | 1.299× | 96.95 → 74.46 ms | 1.301× |

The minimum paired ratio for the wider combined run was 1.30022×. That pass is marginal. Partial compilation on the same GPU already delivered 74.10 ms for NVFP4. Full-model compilation improves absolute D512 throughput slightly and does little for the ratio. The compiler comparison covers 48 timed updates per arm. Only the partial-compile path has the 512-update repeat. With full compilation the cuBLASLt substitution preserved all 53 score triples and the final model, optimizer and random-state digests.

## Learning checks

Two matched 1,500-step runs per precision used the [original D512 warmup and held-out data](../README.md). The [training driver](../../../../../../benchmarks/train_tail_fast.py) checks initialization, data, terminal random stream and original readout code. The steady rates from updates 201–1,500 were 337k / 349k targets/s MXFP8 and 395k / 412k NVFP4 on GPUs 0 / 1. Peak training allocations were 3,198 MiB and 2,829 MiB respectively. The original runs peaked at 5,040–5,042 and 4,765–4,897 MiB.

| Path | Late MXFP8 loss | Late NVFP4 loss | MXFP8 accuracy | NVFP4 accuracy |
|---|---:|---:|---:|---:|
| Original | 0.77751 | 0.78516 | 75.903% | 75.649% |
| Faster | 0.77970 | 0.78880 | 75.812% | 75.598% |

These means use the last five native evaluations for seeds 713 and 714. NVFP4 trailed the original NVFP4 run on both seeds. The fused computations change rounding. The sample is small and does not establish equivalent quality. Keep this path experimental. The [shuffled sequence study](../horizon/orders/README.md) tests the earlier implementation.

On GPU 0 the [MXFP8](lt_training/mx-0.json) and [NVFP4](lt_training/nv-0.json) cuBLASLt reruns matched all 31 evaluation records, final weights and RNG for their respective faster-path controls. The new implementation sustained 376k and 454k targets/s respectively after warmup. These separate runs support the numerical comparison. The interleaved GPU 1 comparison is the timing control.

## Remaining cost

D512 at 8K still needs 1.83–1.89 ms less NVFP4 time with MXFP8 fixed. At 32K, forward plus backward itself falls short. For D1024 at 16K the remaining Muon gap is 0.82–0.85 ms if only NVFP4 improves. A shared speedup helps the ratio less because it benefits both sides.

The [QKV prenorm follow-up](prenorm/README.md) tests direct packing and reconstruction inside backward. It removes the saved normalized BF16 activation for both formats. SiTU still uses row equalization and a current tensor maximum on the NVFP4 path. Producing row peaks in RMSNorm could remove an input scan before the final scale reduction. Switching to a fixed outer factor changes the numerical experiment.
