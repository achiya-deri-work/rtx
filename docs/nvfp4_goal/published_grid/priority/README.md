# L2 priority for packed E128 SiTU weights

[CuTe Muon follow-up](solver/README.md) at 8K cleared the separate phase targets in the selected trials. All four policies lost full update throughput against ordinary NVFP4.

**Keep ordinary stores for full training.** The isolated 8K expert layer gained 1.8–1.9% per AdamW update on both HOME RTX 5090s. The 32K four-block decoder lost 0.16% with AdamW and 0.25% with Muon. The split policy cleared 1.35× forward against full MXFP8 in only one of 12 immediate-reuse groups. The [dynamic scorecard](../../coverage.csv) stays unchanged.

[All group ratios and p50, p95, p99 timings](timing.csv) · [Layer driver](../../../../benchmarks/compare_situ_bank_priority.py) · [Model driver](../../../../benchmarks/compare_situ_priority_model.py) · [Byte checks](../../../../tests/test_situ_bank_priority.py)

## One layer at 8,192 tokens

E128, D768, top four, 256 routed slots per expert, H128. The [published grid](../README.md) uses current BF16 weights and fresh absmax summaries. The split variant gives higher L2 retention priority to the gate/up payload used for dX and to the down payload and scales consumed during forward. All other stores retain ordinary priority. Both variants keep the same streaming BF16 reads, square 4/6 codes, transpose, stochastic backward, FP32 combine and GEMM schedules. The separate release trial returns the two promoted payloads to normal priority after their respective GEMMs.

| GPU and optimizer | Policy | F / MXFP8 | B / MXFP8 | F+B / MXFP8 | Update / MXFP8 | F / prior NV | F+B / prior NV | Update / prior NV |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0 AdamW](compare0.json) | Split | 1.334× | 2.103× | 1.789× | 1.278× | 1.049× | 1.038× | 1.019× |
| [1 AdamW](cross1.json) | Split | 1.333× | 2.142× | 1.815× | 1.282× | 1.041× | 1.030× | 1.018× |
| [1 AdamW](cold1.json) | Split with 256 MiB sweep | 1.299× | 2.141× | 1.791× | 1.276× | 1.044× | 1.031× | 1.018× |
| [1 Muon](compare1.json) | Split | 1.349× | 2.080× | 1.785× | 1.067× | 1.046× | 1.025× | 0.973× |
| [0 Muon](release0.json) | Split with release | 1.328× | 1.960× | 1.711× | 1.094× | 1.023× | 0.998× | 0.994× |

The isolated split Muon run saved 9.4 µs across forward and backward, then spent another 79.9 µs in the optimizer. Explicit release lost all four update groups against ordinary NVFP4 on GPU 0. The alternating screen on that same card measured optimizer medians of 2,415 µs ordinary, 2,523 µs split and 2,418 µs with release. Cache competition is consistent with those results. No hardware counters were collected to attribute the change to a specific level.

The layer harness includes all weight preparation, scatter, the two projections, activation, weighted reduction, all gradients and the optimizer. It uses fixed balanced routes and excludes routing and the shared branch. The control uses MXFP8 for all six GEMMs. The layer Muon implementation uses five batched Newton–Schulz steps. The sweep reads and rewrites 256 MiB before each paired forward outside event timing. It does not simulate the complete decoder. Capture allocations were identical between NVFP4 variants.

## Full decoder with 32,768 targets per update

Both arms use [shared dX fusion](../model/batch/dx/rotary_tiles/dense_muon/panels/rotary/projection_rng/finish64/live/paired/shared_dx/README.md), 165,584,904 parameters, causal BF16 attention, the same optimizer and NVFP4 training. Only the packed weight stores differ. Numbers are pooled medians in ms, ordinary → split. Speedups use paired groups.

| Optimizer | Forward | Backward | Optimizer | Update | Update ratio | Groups improved |
|---|---:|---:|---:|---:|---:|---:|
| [AdamW](model0.json) | 10.211 → 10.184 | 13.071 → 13.133 | 3.710 → 3.721 | 27.046 → 27.096 | 0.99845× | 1/4 |
| [Muon](model1.json) | 10.386 → 10.368 | 12.748 → 12.779 | 6.454 → 6.513 | 29.597 → 29.677 | 0.99753× | 0/4 |

The token count, optimizer implementation and intervening work all differ from the isolated test. The full-model paired comparison only establishes the effect at 32K. The two NVFP4 variants reproduced all 524 archived training triplets for each optimizer. Optimizer state, RNG, weight summaries and validation agreed at updates 12, 140, 268, 396 and 524. This is trajectory replay on seed 711, with no additional independent convergence seeds.

## Method and reproduction

Use the [original model environment and corpus](../model/batch/dx/rotary_tiles/dense_muon/panels/rotary/projection_rng/finish64/live/README.md). Both experiments time CUDA Graph updates with validation, logging, capture and compilation outside the intervals. Four groups use ABBABAAB, BAABABBA, BAABABBA and ABBABAAB separated by four seconds. The model reverses labels for Muon. The layer reverses construction and comparison order on GPU 1. There are 16 samples per arm, six updates per layer sample and 32 per decoder sample. Decoder phase events sample the last update of each block. Ratios use the reciprocal median of the four candidate/control time ratios.

Independent layer screens use an FP32 reference. Stochastic backward draws can differ during screening. Paired checks reset RNG and change the inputs, upstream gradients and dispatch for three updates. They require exact equality of outputs, all gradients, gradient norms, masters, BF16 copies, optimizer state and RNG. The timed NVFP4 pair also checks final values. The diagnostic screen in each JSON always uses immediate reuse. Only paired samples feed the table.

```sh
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_situ_bank_priority "$out/compare0.json" adamw --pair split
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_situ_bank_priority "$out/compare1.json" muon --reverse --pair split
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_situ_bank_priority "$out/cross1.json" adamw --reverse --pair split
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_situ_bank_priority "$out/release0.json" muon --pair release
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_situ_bank_priority "$out/cold1.json" adamw --reverse --pair split --pressure
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_situ_priority_model adamw "$out/model0.json"
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_situ_priority_model muon "$out/model1.json"
python -m benchmarks.report_situ_bank_priority "$out"
CUDA_VISIBLE_DEVICES=0 python -m pytest -q tests/test_situ_bank_priority.py tests/test_situ_published_grid.py tests/test_situ_publish.py
```
