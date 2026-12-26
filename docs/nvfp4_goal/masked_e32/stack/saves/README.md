# E32 shared and routed SiTU at 8,192 tokens

Seed 741, 524 complete updates per arm. Each optimizer ran on its original HOME 5090. The first 12 updates warmed the graphs. Four interleaved groups measured the next 512. Each precision reproduced its own archived history. All candidate NVFP4 graphs matched the NVFP4 control at all five checks, including optimizer state and RNG. This tests schedule equivalence within each precision.

| Full update vs MXFP8 | [AdamW](e32inputs0.json) | [Muon](e32inputs1.json) |
|---|---:|---:|
| NVFP4 control | 1.1550× | 1.1238× |
| Paired stores in both branches and one-grid shared packing | 1.1595× | 1.1257× |
| Reuse token-order codes and overlap routed down packing with gate | 1.1629× | 1.1304× |
| Reuse and overlap plus paired stores | 1.1644× | 1.1296× |

Reuse with overlap gained 0.67% and 0.59% over the respective NVFP4 controls and won all eight groups. The best median wall times still need roughly 0.59 ms and 0.98 ms per update to reach 1.25×. The earlier paired-store isolation on [AdamW](e32save0.json) and [Muon](e32save1.json) gained 0.26% and lost 0.10% with both branches changed. The routed paired-store variant uses a benchmark override. These are single-seed screens and leave the defaults unchanged.

Run [compare_e32_saves](../../../../../benchmarks/compare_e32_saves.py) on each board with its matching CUDA_VISIBLE_DEVICES and CUBLAS_WORKSPACE_CONFIG=:4096:8. Pass the physical board index, a fresh output filename, then either `shared routed both` or `all overlap joint`.

## Where the difference comes from

[Nsight Systems per-update measurements](trace.csv) cover updates 13–24 with 8,192 tokens. The table gives mean microseconds per update, dividing overlap equally between active kernels. Idle gaps are separate. Optimizer time includes clipping. The GEMM row counts only the named PingPongGemm and MXFP8GemmKernel families. Fused gates, projections with other kernel names and the matrix products inside attention are outside that row.

| Region | AdamW MX | AdamW joint | Muon MX | Muon overlap |
|---|---:|---:|---:|---:|
| Named GEMMs | 1,982 | 942 | 1,906 | 906 |
| BF16 FlashAttention | 1,243 | 1,243 | 1,197 | 1,199 |
| Routing kernels | 1,028 | 1,031 | 943 | 960 |
| Rotary | 205 | 209 | 206 | 207 |
| Inductor Triton | 814 | 846 | 786 | 823 |
| Kernel2 and split-K reductions | 507 | 507 | 488 | 488 |
| Other kernels | 2,252 | 1,815 | 2,193 | 1,764 |
| Optimizer kernels | 1,375 | 1,374 | 3,073 | 3,084 |
| Gaps | 668 | 675 | 809 | 816 |
| Graph span | 10,072 | 8,642 | 11,601 | 10,247 |

The named GEMMs account for about 1 ms of savings on each GPU. Cutting 0.98 ms from the remaining 0.91 ms of those GEMMs alone is impossible on the Muon run. Shared costs dominate the remaining time. Saving 100 µs equally in both arms reduces the required NVFP4-only saving by just 20 µs at a 1.25× threshold. Prioritize the other NVFP4 kernels and their producer boundaries over small changes to shared code.

The [AdamW](tracebanks0.json) and [Muon](tracebanks1.json) captures replayed their original histories through step 24. Use the same environment as above. Capture each pair separately with Nsight Systems using CUDA graph node tracing, CUDA profiler API capture range, CUDA and NVTX tracing, and SQLite export. Run `python -P -m benchmarks.trace_e32_saves 0 tracebanks0.json mx joint` on GPU 0 and `python -P -m benchmarks.trace_e32_saves 1 tracebanks1.json mx overlap` on GPU 1. Put the paired SQLite and JSON files under the same stems. Rebuild with `python -P -m benchmarks.report_e32_saves . trace.csv`. Use the interleaved measurements above for throughput.
