# E32 and E128 forward and backward costs

[Interactive tables](index.html) · [All phase means](summary.csv) · [Per-update attribution](phases.csv) · [E32 preparation costs](../masked_e32/stack/gradient_reuse/profile.csv) · [Unprofiled complete-update results](../bidi_targets.csv)

E32 takes 8.292 → 6.694 ms for forward plus backward (1.239×). E128 takes 35.105 → 24.893 ms (1.410×). The second 5090 gives 1.247× and 1.375× respectively. Use the full training scorecard for the 1.25× update target because these phase totals exclude the optimizer.

On GPU 0, routing accounts for 37.2% of E32 NVFP4 forward and 46.3% of E128. [Repair traces](quota/repair.csv) show 26.1 rounds per E32 update and 50.2 per E128 update on average. Their quota kernels alone take 0.338 and 1.570 ms of GPU time respectively. Those costs are already included in the tables. In backward the unchanged BF16 attention core takes 23.3% and 24.2% respectively.

The follow-up [four-pool routing study](pools/README.md) measures complete training and validation through 3,000 updates. E128 improved 3.4–4.9% on steps 1,001–3,000 with the new hard assignment. E32 showed no consistent training gain. This page retains the original single-pool profiles.

The [direct-bin E128 experiment](quota/README.md) reduced the number of quota launches per round but slowed both training runs. The phase tables retain the original E128 schedule.

GPU 0 ran AdamW. GPU 1 ran Muon plus AdamW. The tables below use GPU 0 throughout. The offline viewer can switch boards and sort by either format or by time saved. These traces predate the [E32 residual fusion](../masked_e32/stack/residual/README.md). All 96 profiled updates at steps 13–24 matched the original training histories for their respective formats on seed 741. Use these short Nsight Systems node profiles for attribution. The longer, unprofiled interleaved timing windows determine training speed.

E32 uses six D512 layers and 16 × 512 tokens. E128 uses four D768 layers and 64 × 512 tokens. Top four, H128 routed and H512 shared SiTU, BF16 attention, QK RMSNorm, FP32 RoPE, per-sequence Sinkhorn and pooled hard assignment are common. Both have 1,024 rows per expert. E128 publishes two routed weight layouts during the optimizer step. E32 prepares its weights in forward. E32 also overlaps shared SiTU with assignment. These schedules differ in more than expert count.

Each row reports the mean time in ms and its share of the mean phase span. Simultaneous kernels divide busy time equally. Gaps are intervals without a traced kernel, including graph control and profiler effects. The loss backward kernel marks the start of backward. The first gradient reduction after the embedding merge marks its end. The tables exclude clipping, optimizer and publication. Input packing shared between experts is charged to the routed branch on E128. Its fused QKV gradient includes rotary and QK norm backward. The norm and residual category contains fused elementwise work, auxiliary random draws and the initial embedding lookup. Different training histories can require different repair counts. A routing ratio here does not isolate a precision effect.

## E32 forward

| Operation | MXFP8 ms | Share | NVFP4 ms | Share | Speedup |
|---|---:|---:|---:|---:|---:|
| Residual, norm and other | 0.187 | 5.9% | 0.192 | 7.0% | 0.97× |
| QKV | 0.215 | 6.8% | 0.130 | 4.7% | 1.66× |
| QK norm and RoPE | 0.060 | 1.9% | 0.062 | 2.3% | 0.96× |
| Attention | 0.329 | 10.4% | 0.329 | 12.0% | 1.00× |
| O | 0.099 | 3.2% | 0.066 | 2.4% | 1.50× |
| Router scores | 0.184 | 5.8% | 0.181 | 6.6% | 1.02× |
| Sinkhorn | 0.122 | 3.9% | 0.123 | 4.5% | 1.00× |
| QB, repair and metadata | 0.746 | 23.7% | 0.720 | 26.2% | 1.04× |
| Shared SiTU | 0.324 | 10.3% | 0.218 | 7.9% | 1.49× |
| Routed SiTU | 0.495 | 15.7% | 0.344 | 12.5% | 1.44× |
| Head and loss | 0.031 | 1.0% | 0.031 | 1.1% | 1.02× |
| Gaps | 0.359 | 11.4% | 0.352 | 12.8% | 1.02× |
| total | 3.153 | 100.0% | 2.748 | 100.0% | 1.15× |

## E32 backward

| Operation | MXFP8 ms | Share | NVFP4 ms | Share | Speedup |
|---|---:|---:|---:|---:|---:|
| Head and loss | 0.024 | 0.5% | 0.025 | 0.6% | 0.98× |
| Residual, norm and other | 0.413 | 8.0% | 0.380 | 9.6% | 1.09× |
| Shared SiTU | 0.808 | 15.7% | 0.502 | 12.7% | 1.61× |
| Routed SiTU | 1.104 | 21.5% | 0.683 | 17.3% | 1.62× |
| Sinkhorn and metadata | 0.127 | 2.5% | 0.151 | 3.8% | 0.84× |
| Router scores | 0.335 | 6.5% | 0.335 | 8.5% | 1.00× |
| O | 0.426 | 8.3% | 0.176 | 4.5% | 2.42× |
| Attention | 0.914 | 17.8% | 0.919 | 23.3% | 1.00× |
| QKV + QK norm and RoPE | 0.727 | 14.1% | 0.509 | 12.9% | 1.43× |
| Embedding and head | 0.107 | 2.1% | 0.108 | 2.7% | 1.00× |
| Gaps | 0.152 | 3.0% | 0.158 | 4.0% | 0.96× |
| total | 5.139 | 100.0% | 3.947 | 100.0% | 1.30× |

## E128 forward

| Operation | MXFP8 ms | Share | NVFP4 ms | Share | Speedup |
|---|---:|---:|---:|---:|---:|
| Residual, norm and other | 0.533 | 4.0% | 0.595 | 5.9% | 0.90× |
| QK norm and RoPE | 0.254 | 1.9% | 0.288 | 2.8% | 0.88× |
| QKV | 1.024 | 7.6% | 0.536 | 5.3% | 1.91× |
| Attention | 1.077 | 8.0% | 1.049 | 10.4% | 1.03× |
| O | 0.404 | 3.0% | 0.227 | 2.2% | 1.78× |
| Router scores | 0.229 | 1.7% | 0.228 | 2.3% | 1.01× |
| Sinkhorn | 0.664 | 4.9% | 0.655 | 6.5% | 1.01× |
| QB, repair and metadata | 4.299 | 32.0% | 3.804 | 37.6% | 1.13× |
| Routed SiTU | 3.034 | 22.6% | 1.562 | 15.4% | 1.94× |
| Shared SiTU | 1.231 | 9.2% | 0.520 | 5.1% | 2.37× |
| Head and loss | 0.140 | 1.0% | 0.140 | 1.4% | 1.00× |
| Gaps | 0.540 | 4.0% | 0.510 | 5.0% | 1.06× |
| total | 13.428 | 100.0% | 10.114 | 100.0% | 1.33× |

## E128 backward

| Operation | MXFP8 ms | Share | NVFP4 ms | Share | Speedup |
|---|---:|---:|---:|---:|---:|
| Head and loss | 0.106 | 0.5% | 0.105 | 0.7% | 1.00× |
| Residual, norm and other | 1.280 | 5.9% | 1.264 | 8.6% | 1.01× |
| Shared SiTU | 2.635 | 12.2% | 1.540 | 10.4% | 1.71× |
| Routed SiTU | 6.574 | 30.3% | 2.983 | 20.2% | 2.20× |
| Sinkhorn and metadata | 0.929 | 4.3% | 0.937 | 6.3% | 0.99× |
| Router scores | 0.635 | 2.9% | 0.635 | 4.3% | 1.00× |
| O | 1.285 | 5.9% | 0.707 | 4.8% | 1.82× |
| Attention | 3.584 | 16.5% | 3.578 | 24.2% | 1.00× |
| QKV + QK norm and RoPE | 3.778 | 17.4% | 2.152 | 14.6% | 1.76× |
| Embedding and head | 0.596 | 2.8% | 0.588 | 4.0% | 1.01× |
| Gaps | 0.276 | 1.3% | 0.289 | 2.0% | 0.95× |
| total | 21.677 | 100.0% | 14.779 | 100.0% | 1.47× |

## Reproduction

Start with the [GPU assignment and environment](../masked_e32/stack/concurrent/protocol.md). Set b to a fresh trace directory, and i to the board index. Use the following two commands on each GPU. Place the E32 JSON records in the gradient_reuse directory alongside the other E32 controls and E128 JSON records here in a fresh copy of this study. Keep the SQLite files together under b. The last command reads both GPUs. The [phase report](../../../benchmarks/report_bidi_phases.py) checks these specific graph boundaries and model histories.

```bash
trace=(nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite)
"${trace[@]}" -o "$b/dyprofile$i" python -P -m benchmarks.e32_backward_overlap "$i" "$b/dyprofile$i.json" mx_side_count nv_side_direct_count --trace
"${trace[@]}" -o "$b/widephase$i" python -P -m benchmarks.trace_bidi_phases "$i" "$b/widephase$i.json"
python -P -m benchmarks.report_bidi_phases docs/nvfp4_goal/bidi_phases "$b"
python -P -m benchmarks.view_bidi_phases docs/nvfp4_goal/bidi_phases
```
