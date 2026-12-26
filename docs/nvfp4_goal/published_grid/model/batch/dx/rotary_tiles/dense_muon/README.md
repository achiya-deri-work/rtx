# Grouping dense Muon across decoder blocks

[Protocol](protocol.md) · [Whole updates](steps.csv) · [Optimizer-only change](optimizer.csv) · [Isolated screen](screen.csv)

The four-block E128 decoder already batches the fine-grained expert solves. The remaining Muon matrices are QKV, attention output, shared gate/up and shared down in every block. The previous dense path called the five-iteration solver 16 times per step. For D768 the grouped path calls it four times. Its independent batches contain 144 attention heads, four attention outputs, eight gate or up matrices and four down matrices. No Gram matrix mixes heads, projections or layers.

The existing CuTe momentum kernel writes the clipped Nesterov direction directly into a slice of the batch. The batched PyTorch solver retains its norm, BF16 products, coefficients and iteration count. The original tall layout uses a logical transpose in the solver. A contiguous result is materialized before vectorized writeback when required. The CuTe writeback updates each FP32 master and BF16 parameter in one kernel. The clip reduction, routing optimizer and routed experts stay unchanged.

**Later numerical check.** The original checks below used seed 711. A [three-seed follow-up](panels/learning/README.md) found that grouping the BF16 norm reductions changed one 768 × 512 update at step 525 on seed 713. The solver now retains the original reduction extents and batches the matrix products. The corrected replay recovered the full 3,000-step history for that seed.

The [follow-up SiTU study](panels/README.md) measures the time between CUDA Graph replays and tests smaller hidden gradient buffers.

## Precision comparison

The [32K](update1.json) and [64K](update0.json) records use the same grouped solver for NVFP4 and MXFP8. In each precision, every training loss, accuracy and gradient norm over 524 updates and all five validation readouts matched the [corresponding earlier run](../README.md). Both formats retained the experimental BF16 router input projection. Each speedup compares the medians of 16 blocks per arm on the same GPU.

| Tokens | MXFP8 ms | NVFP4 ms | F+B | Whole update | Group range | NVFP4 targets/s | Remaining for 1.30× |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32,768 | 39.067 | 30.588 | 1.349× | 1.277× | 1.274–1.283× | 1,071,286 | 0.536 ms |
| 65,536 | 74.834 | 57.917 | 1.330× | 1.292× | 1.279–1.295× | 1,131,553 | 0.352 ms |

Both complete updates still miss 1.30×. The last column assumes the MXFP8 time stays fixed. A change saving the same absolute time in both precisions would have to remove 2.32 ms at 32K or 1.53 ms at 64K. At 64K even eliminating the entire 1.44 ms isolated grouped dense update falls short of that estimate. Setup peak allocations were 7,119 / 5,616 MiB at 32K and 12,518 / 9,533 MiB at 64K, MXFP8 first.

## Dense projection screen

| Four blocks | Serial ms | Batched ms | Batched with CuTe momentum and writeback ms | Speedup |
|---|---:|---:|---:|---:|
| [D768](probe1.json) | 2.224 | 1.600 | 1.441 | 1.543× |
| [D1024](probe0guard.json) | 3.145 | 2.633 | 2.418 | 1.301× |

The [unguarded D1024 trial](probe0.json) changed FP32 masters for tall shared down projections. It also changed BF16 weights. The retained path keeps these 1024 × 512 solves separate, using the same CuTe momentum and writeback. Both retained paths matched all model, momentum and master tensors exactly on the screen. D1024 has isolated evidence only. Grouping stays opt-in in the decoder benchmark.

## Changing only the optimizer

The following paired measurements hold NVFP4 and the entire model path fixed. Each comparison changes how the same dense Muon updates execute. Every state and validation check passed at steps 12, 140, 268, 396 and 524. This includes parameters, FP32 masters, momentum, AdamW state, clipping statistics, loss, accuracy and RNG. The benchmark excludes an earlier control that disabled the shared expert input path. The retained serial control builds exactly the same model as the grouped run and checks the sharing mode before timing.

| Tokens | Clip and optimizer ms, serial → grouped | Whole step ms, serial → grouped | Median paired throughput gain | Four group range |
|---|---:|---:|---:|---:|
| [32,768](paired1serial.json) | 7.184 → 6.389 | 31.421 → 30.629 | 2.59% | 2.58–2.71% |
| [65,536](paired0serial.json) | 7.711 → 6.725 | 58.843 → 58.010 | 1.42% | 1.41–1.42% |

The 64K run uses a separate instrumented phase capture, so the change in phase time can differ from the change in whole-step time. The optimizer-only comparisons and the MXFP8 comparisons use separate processes. The grouped NVFP4 medians differ by less than 0.2% across those processes.

## Remaining GPU time

[Nsight groups](families.csv) · [32K kernels](kernels1.csv) · [64K kernels](kernels0.csv)

Both Nsight Systems 2025.6.3 traces reproduced 24 updates per precision, including 12 warmups. Each row sums selected nodes within an update and then takes the median of the 12 measured updates. These are durations in milliseconds under tracing. The table is partial and medians need not add to the full replay span.

| NVFP4 kernel group | 32K ms | 64K ms |
|---|---:|---:|
| Named routing kernels | 5.125 | 11.308 |
| Ping-pong GEMMs | 4.131 | 9.207 |
| BF16 flash attention | 3.231 | 6.632 |
| Routed expert Muon solver | 3.106 | 3.245 |
| Dense and routed Muon lookahead | 1.265 | 1.272 |
| SiTU hidden and derivative | 1.221 | 2.944 |
| QK and V gradient packing | 1.038 | 2.047 |
| Partner tiles | 0.611 | 1.340 |
| Rounding both gradient axes | 0.500 | 1.120 |
| Expert weight preparation | 0.558 | 0.866 |

At 64K the corresponding MXFP8 run spends 10.949 ms on named routing and 6.678 ms on BF16 flash attention. Both are substantial shared costs. The NVFP4-specific SiTU hidden and derivative kernels would need to save about 12% of their time on their own to close the 64K gap. Another option is a combined saving of about 6.5% across those kernels, partner tiles and gradient rounding. These are targets for testing. The trace alone cannot establish whether a kernel is bandwidth or arithmetic limited.
