# Packed setup and reuse on the RTX 5060 Laptop

[Raw samples, config IDs and output hashes](inference_reuse.json) · [Reproduction script](../../benchmarks/qualify_inference_reuse.py) · [API](../inference.md#experimental-inference-snapshots)

This test used an AC-powered HOME RTX 5060 Laptop, WSL, Torch 2.15.0+cu132 and CuTe DSL 4.9. Windows desktop activity was visible on the GPU even between tests. Treat these as functional and startup measurements. The [5090 comparisons](README.md#packed-inference) use separate hardware.

## Fresh-process QKV reuse

For each format, take one ordinary BF16 768 → 2304 projection with 512 rows. Start with an empty tuning directory, use the default extensive effort, then repeat in a second Python process with the same cache. The second process raises if the packed tuner runs. Require the same config ID, byte-identical winner file, and equal SHA-256 hashes of the BF16 outputs for two different inputs. Check eager, fullgraph Inductor and manual CUDA Graph replay after replacing the input in place. Both formats passed.

| Format | Snapshot setup cold / reuse | First call cold / reuse | Replay p50 / p95 / p99 on reuse | Relative L2 vs FP32 |
|---|---:|---:|---:|---:|
| MXFP8 | 895 / 943 ms | 53.63 / 2.55 s | 54.84 / 68.07 / 72.11 µs | 0.0376 |
| NVFP4 | 197 / 250 ms | 26.62 / 0.44 s | 39.90 / 51.24 / 55.17 µs | 0.1394 |

Snapshot setup includes packing and any first-use compilation it triggers. First call includes runtime kernel preparation. A cache hit eliminates search and can still require compilation. MXFP8 ran first in both processes. There was one cold and one reuse process. Each replay percentile describes 32 blocks of 64 calls. The two formats ran sequentially, so these data cannot qualify a speed ratio between them. The output errors concern random inputs and weights.

## Snapshot setup

The old path called PTQ once per ordinary layer before releasing sources for the whole tree. The new path collects replacements before one source-release call per snapshot. It synchronizes the current stream once per affected device at that point. Other work, such as optional offline calibration, can still synchronize.

Benchmark 24 ordinary bias-free BF16 768 × 768 matrices. Verify all packed state entries agree exactly and the snapshot holds zero parameters. Alternate the serial control and batched implementation in four groups of eight, with four seconds between groups. Each observation measures one construction with synchronized wall time. Exclude initial compilation and include the eval copy. The speedup uses the inverse median of the four within-group B/A ratios.

| Format | Serial p50 / p95 / p99 | Batched p50 / p95 / p99 | Paired speedup | Groups faster | Packed buffers |
|---|---:|---:|---:|---:|---:|
| MXFP8 | 10.39 / 11.80 / 12.40 ms | 10.03 / 12.58 / 13.60 ms | 1.005× | 2/4 | 13.92 MiB |
| NVFP4 | 20.57 / 29.67 / 30.63 ms | 19.53 / 27.51 / 28.44 ms | 1.066× | 3/4 | 7.59 MiB |

NVFP4 shows a modest setup benefit in this sample. MXFP8 has no consistent improvement. The tails are descriptive at 16 samples. The change affects snapshot construction only.

## Reproduce

Run on one idle SM120 GPU with a fresh output path.

```bash
out=$(mktemp -d)
python -m benchmarks.qualify_inference_reuse "$out/results.json" "$out/cache"
```
