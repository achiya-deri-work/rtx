# Shared SiTU input during trained MoE prefill

[Protocol and reproduction](protocol.md) · [Paired timings](timings.csv) · [Shared expert trials](trials.csv) · [Setup and reload](startup.csv) · [Compiled quality](scores.csv)

These measurements use the complete 82M decoder with six MoE layers, causal BF16 attention and segmented quota repair from 512 assignments. The comparison changes how we prepare the shared and routed experts. The packed MXFP8 and BF16 columns compare complete models. Each uses the same checkpoint as its NVFP4 pair.

## GPU 0, seed 712

Each row reports median milliseconds and median paired speedups. The NVFP4 times are from the MXFP8 pair. Each pair has 16 samples per arm of 16 CUDA graph replays each. The four timing groups are separated by four seconds. **Reuse alone** compares identical tuned schedules with and without shared input preparation. **With tuning** also includes the shared expert schedule change.

| Tokens | NVFP4 ms | MXFP8 ms | Reuse alone | With tuning | vs MXFP8 | vs BF16 |
|---|---:|---:|---:|---:|---:|---:|
| 128 | 1.310 | 1.335 | 1.021× | 1.033× | 1.019× | 1.020× |
| 512 | 1.491 | 1.651 | 1.009× | 1.022× | 1.107× | 1.130× |
| 8,192 | 6.295 | 7.146 | 1.004× | 1.005× | 1.135× | 1.359× |

At 128 and 512 the routed gather can read the shared expert's packed tokens and swizzled scales directly. The tuner chose the 64×64 TMA output tile. At 8,192 tokens the routed bank chose direct scatter, which encodes its own input. The two branches still reuse the per-row reductions. The shared expert kept the original TMA plan. The small measured change at that size needs replication.

All 24 shared trials passed the exact output check. The [setup](run0/setup.json) and [replay](run0/timing.json) used the same six layer plans. The [journal](run0/observations.jsonl) contains the previous 105 observations followed by the 24 new ones. No trial history changed on reload. The three NVFP4 paths reproduced the same original eager and compiled fingerprints for each shape. The held-out NVFP4 loss was 0.91821 with 71.777% accuracy, compared with 0.91289 and 71.982% for MXFP8.

The first eager calls in the fresh process still took 10.13, 7.72 and 6.74 seconds in execution order (8,192, 512 and 128 tokens) with the independent tuned paths. Those calls include first-use kernel and router initialization. Compilation for fullgraph replay took another 8.20, 8.00 and 8.16 seconds. These individual startup observations are separate from steady latency.

## GPU 1, seed 711

| Tokens | NVFP4 ms | MXFP8 ms | Reuse alone | With tuning | vs MXFP8 | vs BF16 |
|---|---:|---:|---:|---:|---:|---:|
| 128 | 1.219 | 1.256 | 1.013× | 1.038× | 1.030× | 1.071× |
| 512 | 1.374 | 1.620 | 1.011× | 1.025× | 1.178× | 1.134× |
| 8,192 | 6.049 | 6.846 | 1.007× | 1.008× | 1.132× | 1.363× |

All 24 shared trials passed. The selected TMA tiles were 64×64 at 128 tokens, 64×128 at 512 and the original tile at 8,192. The [replay](run1/timing.json) reproduced the [setup](run1/setup.json) plans and left the [journal](run1/observations.jsonl) unchanged. Held-out loss and accuracy were 0.92181 and 71.756% for all three NVFP4 paths, 0.91840 and 71.857% for MXFP8.

The gain from reusing inputs is small on both cards. At 512 tokens on GPU 1 one group regressed to 0.977×. Keep this integration experimental. The comparison covers batched prefill. Incremental decoding needs a separate measurement.

## Reusing compiled routing code

On GPU 0, six compatible layers needed three Inductor compilations per new shape in inference mode, down from 18. Each layer still owns its conditional CUDA graph and mutable buffers. A [separate test](reuse.csv) measured first eager calls after priming the process. Across three shapes and two trials per arm the median dropped from **3.790 s to 0.700 s**. The ranges were 3.415–3.883 s and 0.687–1.178 s. This excludes snapshot conversion and outer fullgraph compilation. The test establishes a first-use saving only. The earlier prefill tables used independent compiler calls in both arms.
