# Transferring the E32 stream schedule

**Keep the current E64 and E128 schedules.** We screened eight variants and the existing schedule with optimizer-prepared H128 weights in every arm. The [E32 gain](../finish/backward/README.md) depended on shape. The larger pools showed little benefit to whole updates. This screen covers the existing AdamW writer and preassigned routes. It does not compare optimizer packing with fresh packing.

| Pool | Schedule | Backward µs | Backward ratio | Complete µs | Complete ratio | Faster updates |
|---|---|---:|---:|---:|---:|---:|
| E64, D1024, top 8, 4K | Current | 228.09 | 1 | 830.13 | 1 | — |
| E64 | Two streams, 64-column stripe | 232.34 | 0.983× | 831.32 | 0.999× | 3/12 |
| E64 | Tile then hidden first | 234.21 | 0.974× | 836.98 | 0.992× | 0/12 |
| E128, D768, top 4, 8K | Current | 202.23 | 1 | 1042.95 | 1 | — |
| E128 | Two streams, 64-column stripe | 197.81 | 1.022× | 1046.57 | 0.997× | 0/12 |
| E128 | Tile then hidden first | 201.93 | 1.000× | 1042.10 | 1.001× | 9/12 |

Times are medians. Ratios are medians of paired current time divided by variant time. The 64-column stripe improved E128 backward in 12/12 observations. AdamW took 756.54 µs versus 749.79 µs in those same updates. The measurement alone cannot explain the difference. E128 used GPU 1 and E64 used GPU 0. A single shape per device and randomized screens cannot establish production wins.

[All nine schedules](results.csv) include the 128-thread transpose with both launch orders, two stripes, both submission orders for concurrent down dW and hidden-gradient work, and combinations. Torch RNG and the existing product implementations stay intact. The [benchmark-only graph rewrite](../../../../../../benchmarks/situ_pool_overlap.py) pairs products via the input tensors. No library changes.

The [driver](../../../../../../benchmarks/screen_situ_pool.py) checks output and four gradients against FP32, compares all NVFP4 variants on three changes of inputs, routes and gradients with matched CUDA RNG, then compares final outputs, gradients, packed bytes, master and moments. It shuffles variants independently each round and discards four warm rounds before 12 observations of six changing updates. Each step includes clipping and AdamW and follows a 256 MiB sweep outside the events. The [initial screen](initial/results.csv) matched timed draws but used sequential RNG draws during setup. The repeat above also resets before every build, giving identical FP32 comparison scores.

Use two idle HOME 5090s with Torch 2.15.0+cu132 and CuTe DSL 4.9.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.screen_situ_pool "$out/screen0.json" 64
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.screen_situ_pool "$out/screen1.json" 128
CUDA_VISIBLE_DEVICES='' python -m benchmarks.report_situ_pool "$out"
```
