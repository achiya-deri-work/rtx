# Packed Edu attention backward after Muon

The 12 attention blocks took **44.27 ms** in backward, down from **47.37 ms**
in the [Muon run](../muon/README.md). Throughput rose **1.54%** on GPU 1
of the dual RTX 5090 workstation. The two changes saved 3.10 ms in GPU traces
and the matched wall times improved by 2.84 ms per update.

| Timing | Previous | New |
|---|---:|---:|
| Model including table refresh | 147.350 ms | 144.434 ms |
| Optimizer and clipping | 39.279 ms | 39.352 ms |
| GPU step | 186.629 ms | 183.786 ms |
| Wall step | 187.417 ms | 184.577 ms |
| Positions/s | 273,188 | 277,391 |
| Peak allocated / reserved | 17.37 / 22.70 GiB | 17.37 / 22.70 GiB |

Each sequential arm ran 96 updates with the same initial state, batch hashes,
mask positions, sequence pair counts, expert and optimizer schedules. Timing
covers updates 17–96, excluding compilation, tuning, validation and profiling.
The four successive 20-update windows saved 3.13, 2.78, 2.75 and 2.70 ms
per update. Both arms used the local linear-router FineWeb-Edu harness,
51,200 positions, E100 top four at 2,048 slots/expert, D1024, 16 heads of
width 64, MXFP8 attention, NVFP4 projections and experts, and full Muon.
Neither run needed scale repair. The mean loss over the last 20 updates was
2.3250 and 2.3332. This short timing comparison cannot establish a quality
difference or convergence parity.

## GPU work across 12 layers

| Three matched traces at p10, p50 and p90 attention work | Previous ms | New ms |
|---|---:|---:|
| Attention forward | 16.902 | 16.916 |
| QKV prenorm gradients | 4.410 | 2.183 |
| MXFP8 backward core | 17.024 | 16.121 |
| Other attention backward | 25.932 | 25.962 |
| Total attention backward | 47.366 | 44.266 |

The trace averages apportion overlapping kernels. The separate wall-time
measurements include the training harness. Router forward varied by +0.68 ms
in the three trace samples, so the traced step delta differs from the
80-update steady result.

**Prenorm.** Each program streams 64 full rows, accumulating FP32 gain
partials while computing dX. This saves a second read of the residual
and upstream derivative. At D1024 the single-pass kernel won at 32,768
and 51,200 rows and lost at 4,096, 8,192 and 16,384. It runs only with
both gradients requested, at least 32,768 rows and no partial 64-row group.
The four-warp reduction preserved dX exactly in the screen. Gain gradients
differed by about 2e-7 in relative L2 from changing FP32 summation order.
Partial storage at 51,200 rows increased from 1.56 to 3.13 MiB. The training
peak stayed unchanged.

**CuTe backward.** The old kernel shuffled adjacent P and dS pairs between
lanes to restore token order before MMA. Plan 43 keeps each lane's pairs
together, permutes the transposed Q and dO loads to match, and maps the
FP32 dQ atomic writes back to token order. Each 32-token scale group is
unchanged. The async loader zero-fills all three statistics of missing
query rows. Key tails still use an explicit mask. A separate fast path for
complete sequences gave little additional benefit in screening and would
duplicate the loop. Three-stage buffering was slower.

The native opening changes only for bidirectional MHA64 with 16 heads,
100 slots and a 1,024 bound on the supported packed path. Plan 44 tests
a different compiler optimization level. The tuner can still choose the
older plans. Longer sequences, cross-attention, causal, gain-corrected and
GQA paths keep their existing eligibility rules.

## Isolated schedule comparison

The compiled block comparison holds the new prenorm implementation fixed
and compares plan 41 with plan 43. Both arms use the same prepacked weights
and reset CUDA RNG for gradient validation. Each of the four real length
profiles uses synthetic inputs. The order is ABBABAAB, BAABABBA,
BAABABBA, ABBABAAB with four seconds between profiles. Each sample is the
median of 12 graph replays. Ratios are paired per profile before taking
the median.

| Projection format | Previous backward | New backward | Median speedup | Range | Max gradient relative L2 |
|---|---:|---:|---:|---:|---:|
| [NVFP4](edu-attention-paired-nvfp4.json) | 3.802 ms | 3.726 ms | 1.023× | 1.020–1.024× | 0.0115% |
| [MXFP8](edu-attention-paired-mxfp8.json) | 5.442 ms | 5.389 ms | 1.013× | 1.010–1.016× | 0.0094% |

All forward outputs were bitwise equal. The gradient comparison uses the
previous MXFP8 implementation, including FP32 atomic dQ accumulation.
The focused tests also cover changing offsets under fullgraph replay,
empty slots, tails, long-sequence fallback and an FP32 prenorm oracle.

```bash
python -m benchmarks.benchmark_edu_attention build/edu-pairs --paired-rows --precision nvfp4
python -m benchmarks.benchmark_edu_attention build/edu-pairs --paired-rows --precision mxfp8
```

[Updates](updates.csv) · [Metrics](metrics.csv) · [Phases](phases.csv) ·
[Components](components.csv) · [Operations](operations.csv) · [Trace samples](samples.csv)

[Matched 3,000-step convergence check and curves](convergence/README.md)
