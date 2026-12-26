# Symmetric Muon updates for the four-block E128 decoder

[Optimizer profile](optimizer.csv) · [Solver screen](screen.csv) · [Full NVFP4 steps](steps.csv) · [Matched loops](timing.csv) · [Validation costs](overhead.csv)

**The new dense solver improved full NVFP4 training by 1.41% on HOME GPU 0.** All four paired groups gained 1.37–1.43%. The [same-model comparison](same.json) used seed 711 at 32,768 local tokens. Relative to the previous dense solver, the new graph reproduced every training loss, accuracy and gradient norm for 524 updates. Parameters, FP32 masters, optimizer state, RNG, expert maxima and held-out results agreed at updates 12, 140, 268, 396 and 524. The validation here used the native gradient-disabled readout. The full-loop comparison below uses the common gradient-enabled MXFP8 readout.

| NVFP4 training | Previous grouped Muon | Symmetric Muon |
|---|---:|---:|
| Forward | 10.392 ms | 10.388 ms |
| Backward | 13.110 ms | 13.115 ms |
| Clip and optimizer | 6.595 ms | 6.186 ms |
| Whole update | 30.136 ms | 29.726 ms |
| Incremental resident allocation | 2,040.59 MiB | 2,040.84 MiB |

Phase events sample the final replay of each 32-step block. Whole-update medians include every step. The paired gain is the reciprocal of the median candidate/control time ratio. The screen and the complete update used different GPU clocks and launch contexts.

## What changed

The five Newton–Schulz iterations use CuTe for both the BF16 Gram matrix and the polynomial of that Gram matrix. Each 64 × 64 tile below the diagonal also supplies its mirror. Only freshly formed symmetric matrices qualify for the polynomial. The last product of each iteration still uses Torch with the original beta and FP32 accumulation.

Each Q, K and V head remains independent, as does each O projection. Each shared gate, up and down matrix retains its original norm reduction. The normalized gate and up matrices and logical transposes of the down matrices then enter a single batch of twelve 512 × 768 matrices. Joining creates a contiguous temporary. The down updates return to physical layout for writeback. Neither step mixes values across matrices. The router and other AdamW parameters, clipping, Nesterov momentum, all learning rates and the precision of the weights stay fixed.

The [direct product screen](gram1.json) tested 12 shape and operation combinations, including tall down matrices. All candidate outputs agreed with the Torch inputs to the next operation. In the [complete dense solver screen](dense0.json), 32 updates with changing gradient magnitudes and clipping coefficients reproduced every BF16 model, FP32 master and momentum tensor. Symmetry reduced median dense time from 1.556 to 1.165 ms. Joining the shared solves reduced this further to 1.134 ms. The benchmark is opt-in for D768 with four layers. Public defaults are unchanged.

## Profiling and rejected changes

The original [optimizer replay](prof.json) used the actual E128 model and update code with synthetic fixed BF16 gradients. The uninstrumented graph took 6.45 ms in either format on HOME GPU 1. Recording individual operations raised the median to 6.80 ms. Use the instrumented figures for attribution only. The dense solve took 1.50 ms, all routed momentum launches together took 1.20 ms and the four non-final applications across all banks took 1.05 ms. The final application including publication took 0.97 ms. Clip and preparation took 0.50 ms.

[Splitting the routed H128 banks](chunks1.json) after the original norm reduction slowed all eight combinations of width, bank and peak collection. For E128, gate/up took 0.744 ms intact and 0.764 ms with 128 matrices per chunk. Down took 0.360 ms intact and at least 0.373 ms split. Keep complete banks. This screen measures net latency and does not identify the cache hit rate.

## Matched precision comparison

On [HOME GPU 1](live.json), both MXFP8 and NVFP4 used the new solver. Every training triplet and all 17 primary validation means per precision agreed with the archived trajectories over 1,700 steps.

| Clock | Median MXFP8 ms/update | Median NVFP4 ms/update | Paired speedup | Groups ≥1.30× |
|---|---:|---:|---:|---:|
| GPU training | 38.044 | 28.839 | 1.31827× | 4/4 |
| Through metric readback | 38.048 | 28.843 | 1.31820× | 4/4 |
| Through validation and logging | 40.019 | 30.815 | 1.29664× | 0/4 |

Summing all wall intervals yields 816,364 MXFP8 and 1,062,069 NVFP4 targets/s, a ratio of 1.301×. The prespecified paired statistic misses 1.30×. Individual groups range from 1.29229× to 1.29957×. With an NVFP4 wall interval near 30.8 ms, a representative 1.29664× pair needs roughly 80 µs of NVFP4-only savings or 345 µs of equal savings on both arms to reach 1.30×. This estimate holds clocks and the validation cadence fixed.

The [matched loop protocol](../README.md) keeps the fused shared reductions on both arms. Training, readback and wall ratios are medians of four within-group ratios. In each arm, 100 warmups precede 16 blocks of 100 updates, each followed by validation on 524,288 targets. The order alternates with four-second gaps. GPU-resident inputs, local flushed logging, no checkpoint writes. Setup, pauses and diagnostic evaluation are outside the measured interval. Replays of seed 711 are timing and parity evidence only.

## Reproduction

Start at the repository root in the [original training environment](../../../../../README.md). Use fresh output paths. To recheck the archived results, run the report without a directory.

```sh
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
export CUDA_VISIBLE_DEVICES=1
python -m benchmarks.profile_situ_muon_update "$out/prof.json"
python -m benchmarks.probe_situ_muon_chunks "$out/chunks1.json"
python -m benchmarks.probe_situ_muon_gram "$out/gram1.json"
python -m benchmarks.compare_situ_muon_symmetric live "$out/live.json"
export CUDA_VISIBLE_DEVICES=0
python -m benchmarks.probe_situ_muon_symmetric "$out/dense0.json"
python -m benchmarks.compare_situ_muon_symmetric same "$out/same.json"
python -m benchmarks.report_situ_muon_symmetric "$out"
python -m pytest -q tests/test_situ_muon_symmetric.py tests/test_situ_dense_muon.py tests/test_situ_h128_muon.py tests/test_sparse_muon_sym.py
```
