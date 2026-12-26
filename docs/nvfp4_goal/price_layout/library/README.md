# E128 training and flat routing

**Local logging and host readback add about 13–14 μs per update.** Validation every 100 steps accounts for 99.3% of the additional time beyond the GPU training interval. The four-layer model queues full updates in a CUDA graph with GPU-resident data. A trainer that synchronizes for every log line or loads batches from disk needs a separate measurement.

[Protocol](protocol.md) · [Training timings](timing.csv) · [Overhead](overhead.csv) · [Routing stage](prices.csv) · [AdamW](liblive0.json) · [Muon](liblive1.json)

## Full training at 32,768 tokens per update

Both formats use the same library router. Each ratio compares full MXFP8 projection training with NVFP4 projection training on the same GPU, including the optimizer. The attention core is BF16. The wall timer also includes MXFP8 validation and local logging. The table gives paired ratios and the range across four groups.

| Optimizer | GPU | Through metric readback | Wall | Wall range | Groups ≥1.30× |
|---|---:|---:|---:|---:|---:|
| AdamW | 1.3583× | 1.3582× | 1.3345× | 1.3299–1.3359× | 4/4 |
| Muon | 1.3255× | 1.3254× | 1.3040× | 1.29965–1.3068× | 3/4 |

| Per update | Mean host readback and setup | Mean validation | Mean local logging and bookkeeping |
|---|---:|---:|---:|
| AdamW MXFP8 | 4.11 μs | 1.842 ms | 9.39 μs |
| AdamW NVFP4 | 4.18 μs | 1.838 ms | 9.23 μs |
| Muon MXFP8 | 4.64 μs | 1.848 ms | 8.85 μs |
| Muon NVFP4 | 4.50 μs | 1.874 ms | 8.85 μs |

The [earlier graph trace](../../published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/README.md) separately measured 9.53 μs of NVFP4 graph boundary work and copies at 32K. In that trace, clipping and optimization cost 6.41 ms with MXFP8 and 6.40 ms with NVFP4. That common cost diluted a 1.362× forward and backward speedup to 1.286× per complete update.

All 6,800 seed-711 training records and 68 primary held-out means matched the reference exactly. This verifies implementation equivalence. It adds no independent convergence seeds. The [prototype](../README.md) and this library replay both put Muon near the threshold. One of the eight new wall groups missed it.

## Library implementation

`RoutingKernelConfig(qb_backend="native_warp_fused", qb_threads=256)` selects the new two-kernel round. A warp computes the price-adjusted cutoff, then cooperating warps write the adjusted FP32 scores in expert order through a padded shared tile. The existing byte selector reads each contiguous column. Inductor sees the scratch allocation. Existing token indices and explicit defaults are preserved. The autotuner can measure this option for eligible flat pools. Independent packed pools keep warp selection.

The [GPU 0](libprobe0.json) and [GPU 1](libprobe1.json) probes measure five pricing rounds, initial selection and loads. The schedule won all 88 groups across 11 shapes and two GPUs. The control uses 128 producer threads and the candidate uses 256, so the comparison includes the launch geometry. These ratios apply only to this stage.

| Tokens | Experts | Top K | GPU 0 | GPU 1 |
|---:|---:|---:|---:|---:|
| 4,096 | 32 | 2 | 1.71× | 1.64× |
| 4,098 | 36 | 6 | 1.47× | 1.42× |
| 8,192 | 64 | 8 | 1.58× | 1.56× |
| 15,360 | 60 | 6 | 1.76× | 1.77× |
| 30,720 | 60 | 6 | 1.82× | 1.82× |
| 16,384 | 96 | 6 | 11.30× | 11.36× |
| 4,096 | 128 | 4 | 1.73× | 1.76× |
| 8,192 | 128 | 4 | 1.97× | 1.97× |
| 16,384 | 128 | 4 | 1.89× | 1.91× |
| 32,768 | 128 | 4 | 1.90× | 1.90× |
| 65,536 | 128 | 4 | 1.60× | 1.58× |

E96 at 16K is exceptional because the previous wide policy falls back to an ordinary narrow radix kernel there. At E128 and 32K the stage fell from 384.6 to 201.9 μs on GPU 0 and from 370.8 to 195.2 μs on GPU 1. The whole-model comparison above enables it on both sides.
