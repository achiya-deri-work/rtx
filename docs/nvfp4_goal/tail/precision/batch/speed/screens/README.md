# D512 development measurements

GPU 0, 8,192 tokens, 16 blocks, per-head QKV Muon. A resident convergence job from this study was temporarily paused. It retained memory and did no GPU work during each measurement. A local guard checked the parked process and excluded other compute clients. These diagnostic runs guide implementation choices. Use the [dedicated comparisons](../protocol.md) for qualification.

| Variant | MXFP8 ms | NVFP4 ms | Paired gain | NVFP4 optimizer ms |
|---|---:|---:|---:|---:|
| [Compiled shared operations and tuned layers](screen4.json) | 28.15 | 24.46 | 1.151× | 9.92 |
| [Also batch head updates](screen6.json) | 26.17 | 22.49 | 1.163× | 7.83 |
| [Also fuse QK and RoPE](screen7.json) | 24.24 | 20.54 | 1.179× | 7.75 |

The [Nsight Systems kernel totals](trace.csv) cover three warmed NVFP4 updates of the first variant. Total kernel time is 24.12 ms per step. The 448 individual BF16 norm calls cost 1.48 ms and 416 single-tensor FP32 additions cost 0.99 ms. The QK normalization and RoPE code also issued separate Triton kernels. To reproduce the profile, run `nsys profile --trace=cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop --kill=none --export=sqlite python -m benchmarks.trace_tail_fast nv --tune` with the parent environment. The original profiler stopped the traced process after the capture range. The SQLite export contains the three complete replays. Use the unprofiled JSON for elapsed times.

The [optimizer screen](muoncheck.json) compares ten changing gradients, including a zero logical matrix. In the initial trial FP32 conversion before foreach applied to all shapes. The integrated variant restricts it to the 64-row matrices. The first two full-model runs agree exactly on all 53 score triples, optimizer and weight digests, CUDA RNG and the ten subsequent instrumented updates, for each precision. The CuTe variant preserves the random stream and changes reduction order. Its initial NVFP4 gradient cosine to eager was 0.99971, with relative L2 difference 0.024. It needs a separate learning check.

These source deltas reconstruct the earlier benchmark versions from the final implementation for the [first](history4.diff), [second](history6.diff) and [third](history7.diff) runs. They exclude the local exclusivity guard used for the development measurements.
