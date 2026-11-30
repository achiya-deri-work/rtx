# FA4 packed GQA backward on two SM120 laptops

The two-way query split recovered the [1, 511] regression. A second schedule for batches of short sequences also improved the batch of eight 128-token sequences. Both use the existing SM120 backward math. The cumulative patch is based on #3109 at 064643897f27c3d7b2058743d9e4dbdbf0d66325. The main baseline is 6de69f35f73de320fb4340a408755a6a14fb1f06.

[Cumulative FA4 patch including regression tests](fa4_sm120_packed_query_split.patch) · [Raw paired timings, traces, native code and reproduction scripts](fa4_sm120_packed_query_split.zip)

## Matched replay results

BF16 causal attention, D128, eight Q heads and two KV heads. The times below are medians of ten warmed CUDA-event blocks in microseconds. Combined replay runs backward on the captured forward outputs. The shipped series interleaved all four source versions per shape on the same device.

| GPU | Packed lengths | Main backward | #3109 backward | Previous patch backward | New backward | Previous combined | New combined |
|---|---|---:|---:|---:|---:|---:|---:|
| 5070 Laptop | 129, 257 | 56.5 | 63.5 | 52.4 | **40.2** | 65.3 | **53.0** |
| 5070 Laptop | 1, 511 | 82.1 | 93.6 | 88.7 | **67.3** | 114.7 | **93.1** |
| 5070 Laptop | 8 × 128 | 76.0 | 94.0 | 94.2 | **67.1** | 113.5 | **86.3** |
| 5070 Laptop | 1, 1023 | 219.5 | 242.9 | 243.5 | **197.0** | 323.4 | **260.1** |
| 5060 Laptop | 129, 257 | 68.0 | 75.8 | 62.2 | **53.0** | 78.3 | **67.2** |
| 5060 Laptop | 1, 511 | 101.2 | 110.4 | 109.8 | **87.3** | 144.7 | **122.2** |
| 5060 Laptop | 8 × 128 | 82.0 | 106.9 | 106.9 | **72.7** | 132.4 | **102.6** |
| 5060 Laptop | 1, 1023 | 276.4 | 293.3 | 296.6 | **253.3** | 412.6 | **370.5** |

Across the 25 eligible packed layouts, each shape receives equal weight. Speedup is the median of matched baseline-time / new-time ratios within a shape. The table aggregates those speedups with a geometric mean. The 1,025-token case exercises the unchanged fallback and is excluded.

| GPU | Phase | vs main | vs #3109 | vs previous patch | Shapes ahead of previous |
|---|---|---:|---:|---:|---:|
| 5070 Laptop | Backward | 1.230× | 1.451× | 1.225× | 24/25 |
| 5070 Laptop | Combined | 1.175× | 1.346× | 1.175× | 25/25 |
| 5060 Laptop | Backward | 1.179× | 1.345× | 1.185× | 24/25 |
| 5060 Laptop | Combined | 1.168× | 1.277× | 1.135× | 23/25 |

On the 5060, combined throughput fell to 0.964× the previous patch for [63, 65] and 0.981× for [0, 31, 129, 0, 65]. The 5070 improved combined throughput on all 25 eligible layouts. timing.csv in the archive includes per-shape absolute times, paired ratios and the number of winning blocks.

## Kernel changes and ablations

1. **Split long query loops.** With a host Q-length bound of at least 192 rows (or a conservative bound from the packed total), two CTAs share the causal Q-tile interval for a KV tile/head split. The rectangular grid visits low KV tiles across heads and sequences first. Each CTA checks its device-resident K length before touching the tile. The two parts share the existing FP32 atomics for dQ, dK and dV. Two Q and dO stages overlap loads with the loop. The initial screen included four query parts, narrower KV tiles, a wider Q tile, and masking only boundary tiles.

2. **Keep short batches compact.** For four to eight sequences above 512 total Q or K tokens with host Q and K bounds of at most 160, the launch uses the supplied K bound to size its grid, two head splits per KV head, and one query part. For eight sequences of 128 keys, the bound limits every sequence to two KV tiles. Other short queries keep the single-stage path. The new bounded path adds at most three KV-tile counts to the compilation cache for this family. CUDA scalar bounds use host-available totals for selecting the query split without reading device data.

3. **Combine backward preparation.** A Triton kernel computes rowwise O·dO, adjusts for a gradient of LSE when present, converts LSE to log base two, and clears the valid padded FP32 accumulator tiles. It preserves separate Q and K offsets. The existing combined conversion writes the three BF16 gradients. The ordinary contiguous split-head path now launches three kernels. Strided output buffers use the upstream conversion kernels.

| 5070 backward ablation, µs | [1, 511] | [129, 257] |
|---|---:|---:|
| Previous patch | 86.9 | 53.4 |
| Two query parts and staged Q/dO | 71.7 | 46.3 |
| Also fuse preparation | 70.0 | 45.2 |
| Rectangular indexing with staged Q/dO | 67.8 | 43.4 |
| Rectangular indexing and fused preparation | 66.8 | 42.8 |

These ablations span two separate interleaved series. Use the shipped series for final comparisons. Clocks and desktop activity were unmanaged, especially on the 5060.

## Profiling and memory

On [1, 511], baseline Nsight Systems traces attributed 87% of backward kernel time to the previous patch’s attention kernel on each laptop. Nsight Compute recorded 72 launched CTAs for the previous patch and 256 for the split grid, which includes CTAs that exit on length checks. The resource count changed from 255 to 243 registers per thread and from 54,272 to 70,656 bytes of dynamic shared memory per CTA. The query-split counter captures used the candidate with the same kernel path for this geometry.

On the 5070 Laptop, the profiled kernel fell from 79.4 to 61.0 µs while tensor-pipe activity moved from 59.30% to 56.54%. L2 traffic increased from 26.0 to 32.3 MB. This supports shorter per-CTA work and less time waiting for the last blocks as the explanation. DRAM byte counters were unavailable.

On the 5060 Laptop, the profiled kernel fell from 99.7 to 82.2 µs while tensor-pipe activity moved from 56.90% to 55.08%. L2 traffic increased from 26.0 to 32.3 MB. This supports shorter per-CTA work and less time waiting for the last blocks as the explanation. DRAM byte counters were unavailable.

On eight × 128, the selected bounded grid launches 64 CTAs. The archive retains both kernel counter captures for that geometry and the disassembly for both key geometries on the 5070.

On the 5070 Laptop, incremental peak PyTorch allocation for [1, 511] was 5.29 MiB versus 5.29 MiB previously. For eight × 128 it was 11.33 versus 12.46 MiB. Live allocated bytes returned to the warmed baseline at each ten-call checkpoint through 40 eager backward calls.

On the 5060 Laptop, incremental peak PyTorch allocation for [1, 511] was 5.29 MiB versus 5.29 MiB previously. For eight × 128 it was 11.33 versus 12.46 MiB. Live allocated bytes returned to the warmed baseline at each ten-call checkpoint through 40 eager backward calls.

## Qualification

The dispatch is scoped to non-deterministic causal BF16, Dq = Dv = 128, 8 Q heads and 2 KV heads, one to eight packed sequences, and 1–1,024 total rows independently for Q and K. Local attention, custom scores or masks, learnable sinks, block sparsity, and seqused inputs use the upstream policy. Forward is unchanged.

Both laptops passed the independent FP32 O, natural-log LSE, dQ, dK and dV checks on all 26 geometries. Worst relative L2 errors were 0.00197 for O, 7.53e-08 for LSE and 0.00318 across gradients. The public autograd and preallocated strided-output tests also passed. The repository regression selection passed 12 tests on each laptop, including the packed dispatch and upstream TMA varlen cases.

Nine additional packed Q/K offset combinations per GPU exercised CUDA-graph replay on reused storage with a nonzero incoming LSE gradient and a nondefault softmax scale. They covered empty sequences, fully masked rows, unequal lengths, strided input tensors and the bounded grid. Separate backward captures passed with host integer, omitted and CUDA scalar Q bounds. The intermediate candidate failed capture with the CUDA scalar because the head-split heuristic converted a device comparison to a Python boolean. The delivered patch uses a host-available upper bound in that decision.

Public torch.compile(fullgraph=True) failed in the unchanged forward entry point on the upstream PR and the improved patch on both GPUs. On Torch 2.13, Dynamo rejects torch._guards.active_fake_mode inside FA4’s is_fake_mode(). CUDA graph replay and fullgraph compilation are separate checks. Full upstream CI, model-step throughput, other Torch versions and other architectural families were outside this experiment.

Hardware was a GeForce RTX 5070 Laptop GPU on driver 610.88 and a GeForce RTX 5060 Laptop GPU on driver 621.14, both under WSL with Torch 2.13.0+cu132, CuTe DSL 4.7.0 and QuACK 0.6.4. No software was published.
