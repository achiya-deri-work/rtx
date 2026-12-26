# Small H128 frozen experts on two RTX 5090s

The [first pilot](../README.md) used fixed double buffering. The [new CuTe kernel](../../../../../rtx/kernels/situ_inline.py) lets the first-hit tuner choose the tile, warp count and shared-memory buffer count independently. All 12 selections used 16 rows and 16 warps. K512 with one buffer won on both boards for D1024. Most of the improvement came from keeping activation packing and both GEMMs together.

```python
with rtx.inference(moe, tune_inline_situ=True, cache_dir="./inference_cache") as model:
    model(x)  # warm the shape before compilation
    run = torch.compile(model, fullgraph=True, dynamic=False)
```

The [scope and shared-expert rules](../../../../inference.md#frozen-situ-experts) keep the existing default and cache keys. These measurements cover frozen square weights, an input row scan, routed gate/up, SiTU with 4/6 fitting, down and FP32 combine. They exclude routing, shared experts and snapshot construction. The per-slot BF16 down output still goes to global memory. These are inference results. The 4K and 8K training gaps remain separate.

The [trained prefill follow-up](../prefill/README.md) measures live routing and the new shared-pack search on two checkpoints.

## Search

The full sweep varied M16/32, K64/128/256/512, 8/16 warps and 1/2/3 shared buffers. N stays at 256 so a block has all 128 gate/up pairs. M32 reuses each gate weight fragment across two stripes. K must divide D, the panel count must cover the chosen depth and M32 requires more than 16 slots. Each warp participates in quantization and MMA as scheduled. With one buffer there is an extra barrier before reuse. Double buffering alternates tiles. Triple buffering prepares a panel ahead. There are no dedicated producer warps or asynchronous TMA input transfers here.

Each of 188 legal workload and schedule combinations matched frozen NVFP4 TMA exactly with changed assignments and weights at four input scales including zero. The best time per buffer depth in microseconds includes other tile choices, so these minima do not isolate the causal effect of buffering.

| E / D / top k | Tokens | Slots | Trials | One | Two | Three |
|---|---:|---:|---:|---:|---:|---:|
| 32 / 512 / 4 | 128 | 16 | 18 | 9.73 | 9.73 | 10.90 |
| 32 / 512 / 4 | 256 | 32 | 36 | 9.73 | 9.73 | 11.30 |
| 32 / 512 / 4 | 512 | 64 | 36 | 10.75 | 10.75 | 12.30 |
| 36 / 768 / 6 | 96 | 16 | 18 | 11.79 | 12.29 | 12.80 |
| 64 / 1024 / 8 | 256 | 32 | 44 | 15.94 | 16.38 | 17.41 |
| 128 / 768 / 4 | 1024 | 32 | 36 | 20.47 | 21.07 | 21.01 |

[GPU 0 screen](sweep0.json) covers the first three rows and [GPU 1 screen](sweep1.json) the last three. Each median uses eight samples of 32 replays with four calls per graph. The [first-hit shortlist](../../../../../rtx/_inline_situ.py) adds 5–8 schedules here, keeping regular plans as controls. The new search ran after the regular search with separate cache entries. It took 3.22–7.09 s per shape with warm dependencies, nine samples and 64 calls per sample. A fresh process recovered all 12 winners unchanged with no new trials in 0.99–1.25 ms per selection. This excludes initial JIT compilation of the selected kernel on restart.

## Held-out CUDA graph replay

Pairs show GPU 0 / GPU 1. The selected K and buffer count appear as K × buffers. Ratios divide pooled median control time by selected time on the same GPU. A is the existing first-hit winner, B the expanded first-hit winner, I the prior fixed whole-CTA prototype and M the faster of two independently screened packed MXFP8 plans.

| E / D | Tokens | K × buffers | B µs | A/B | I/B | M/B |
|---|---:|---|---:|---:|---:|---:|
| 32 / 512 | 128 | 256×1 / 256×2 | 9.47 / 8.98 | 1.487 / 1.511 | 0.972 / 0.974 | 1.326 / 1.345 |
| 32 / 512 | 256 | 256×2 / 256×2 | 9.60 / 9.22 | 1.387 / 1.397 | 0.989 / 1.000 | 1.512 / 1.526 |
| 32 / 512 | 512 | 512×1 / 256×2 | 10.75 / 10.23 | 1.479 / 1.502 | 0.977 / 0.984 | 1.514 / 1.527 |
| 36 / 768 | 96 | 256×2 / 256×1 | 12.56 / 11.78 | 1.266 / 1.304 | 1.008 / 1.032 | 1.325 / 1.362 |
| 64 / 1024 | 256 | 512×1 / 512×1 | 16.61 / 15.88 | 1.449 / 1.454 | 1.032 / 1.031 | 1.648 / 1.657 |
| 128 / 768 | 1024 | 256×1 / 256×2 | 20.76 / 20.98 | 1.232 / 1.171 | 1.012 / 0.964 | 1.981 / 1.884 |

A/B exceeded one in all 48 groups. Substantial ties in the single-call first-hit measurements limit selection precision. The original fixed implementation still wins slightly on several rows. D512 at 128 tokens and D768 at 96 tokens do not consistently reach 1.35× packed MXFP8. The timing holdout reuses screened geometries and does not establish performance on unseen shapes.

The [benchmark](../../../../../benchmarks/tune_situ_inline.py) checks cold selection against a process restart and compares live assignment changes before timing. Each arm has 16 samples of 128 graph replays with eight calls per graph. Four groups use ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps and mirrored order on GPU 1. The I and M controls bracket each group. [Cold 0](cold0.json) · [Cold 1](cold1.json) · [Replay 0](heldout0.json) · [Replay 1](heldout1.json).

## Validation and reproduction

Torch 2.15.0+cu132 and CuTe DSL 4.9. [Tests](../../../../../tests/test_situ_inline.py) cover alignment, tail stripes, live routing, shared packs and fullgraph Inductor. Unfiltered kernel racecheck reported zero hazards and device memcheck reported zero errors on the four reuse cases. With API reporting enabled the CUDA Python bindings probed versions 13030, 13041 and 13050 against driver API 13020, resulting in 44 API diagnostics in the first memcheck. The device run disabled API reports.

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.sweep_situ_inline sweep0.json --ids 1 0 7
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.sweep_situ_inline sweep1.json --ids 12 4 3
for mode in "" "--reload"; do
  CUDA_VISIBLE_DEVICES=0 python -m benchmarks.tune_situ_inline board0 --ids 0 1 7 3 4 12 $mode
  CUDA_VISIBLE_DEVICES=1 python -m benchmarks.tune_situ_inline board1 --ids 12 4 3 7 1 0 --reverse $mode
done
compute-sanitizer --tool racecheck --error-exitcode 60 python -m pytest -q -s tests/test_situ_inline.py::test_reuse
compute-sanitizer --tool memcheck --report-api-errors no --error-exitcode 60 python -m pytest -q -s tests/test_situ_inline.py::test_reuse
```
