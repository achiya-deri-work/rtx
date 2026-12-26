# FP32 master cast and exact NVFP4 scales

A reverse-order CuTe kernel copies gate/up and down masters to their BF16 leaves. It measures the magnitude **after BF16 rounding** to preserve the scale policy. Each warp casts 256 values per round, each lane loads eight FP32 elements and stores four BF16 pairs. Packed unsigned maxima collect even and odd magnitudes before the warp reduction. Two CTAs finalize the two separate FP32 factors. MXFP8 uses the same cast without reductions. Both paths still pack two orientations from BF16. The ordinary BF16-input path is unchanged.

The complete cast and refresh got cheaper. With four microbatches, E128 still falls short at 1.268× forward. The paired AdamW improvement for NVFP4 was 1.3% on E128 and less than 1% elsewhere. Keep the cast opt-in.

## Workload evidence

[Refresh screen](cast_probe.json) on HOME GPU 0. Median µs for twelve randomized samples of twelve replays each after warmup. Each timing includes the cast and both weight banks in both orientations. The reference uses Torch foreach copy followed by the previous refresh, including its NVFP4 peak scan. The alternate cast supports 1, 2, 4, 8 or 16 rounds per warp. These column choices use one for MXFP8 and four for NVFP4 throughout. Both layouts matched byte-for-byte on every refreshed batch of masters.

| E / D | MXFP8 reference → cast | NVFP4 reference → cast |
|---|---:|---:|
| 32 / 512 | 22.79 → 22.64 | 22.67 → 16.61 |
| 36 / 768 | 35.28 → 34.90 | 30.83 → 26.78 |
| 64 / 1024 | 150.08 → 136.58 | 125.16 → 115.06 |
| 128 / 768 | 244.95 → 223.46 | 217.48 → 192.78 |

[Paired layer times](castphase.json), [scorecard](scorecard.csv) under castphase. Same interleaving and balanced workloads as the [accumulation experiment](step.md), GPU 0, except that both formats start with FP32 masters. The forward timer includes one cast and refresh every four passes. Independent correctness replays poison both destination banks and replace the master inputs. They check the BF16 weights, forward output, input, route and both matrix gradients, and RNG state against ordinary dynamic execution in their own format.

| Tokens | E | k | D | MXFP8 / NVFP4 forward | Backward | Groups passing F / B |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 64 | 8 | 1024 | 1.356 | 1.505 | 3 / 4 |
| 7,680 | 36 | 6 | 768 | 1.410 | 1.552 | 4 / 4 |
| 8,192 | 32 | 4 | 512 | 1.300 | 1.021 | 0 / 0 |
| 8,192 | 64 | 8 | 1024 | 1.735 | 1.873 | 4 / 4 |
| 8,192 | 128 | 4 | 768 | 1.268 | 1.422 | 0 / 4 |

E128 needs about 9.3 µs per microbatch to reach 1.35× on the phase medians (182.58 µs MXFP8, 144.51 µs NVFP4). Further progress has to address the paths consuming the packed operands or remove more than 37 µs from refresh. The 53 µs previously observed for a standalone weight scan proved too optimistic as a forecast of recoverable time.

[FP32-master AdamW updates](castopt.json) on GPU 1. Four distinct microbatches per update, four updates per sample, sixteen samples per arm. Both modes copy the FP32 master weights at window entry. The reference uses foreach copy and both modes reuse packed weights. As in the [prior update test](step.md#expert-update-including-adamw), compare every tracked tensor and RNG state for three successive updates, verify weights changed, and check finite state after timing. The ratios are medians of paired group ratios. The layer and update tests exclude the router, shared expert and rest of the model.

| E | NVFP4 reference → cast (ms) | Within NVFP4 | Within MXFP8 | MXFP8 / NVFP4 after cast |
|---:|---:|---:|---:|---:|
| 32 | 1.103 → 1.099 | 0.997× | 0.999× | 1.114× |
| 36 | 1.873 → 1.868 | 1.003× | 0.993× | 1.446× |
| 64 | 3.484 → 3.463 | 1.006× | 1.002× | 1.685× |
| 128 | 3.138 → 3.098 | 1.013× | 1.006× | 1.196× |

## Use and reproduction

Use the [experimental callable](step.md#experimental-usage) with `with step.from_masters(gate_up_master, down_master):` in place of `with step:`. The two master tensors are the source of truth and must be matching disjoint contiguous FP32 matrices. The BF16 weights are temporary mirrors. The caller transfers their gradients to the master parameters, steps the optimizer after exit and checkpoints the masters. After an optimizer update refresh the mirrors before using them outside another window. Manual CUDA graphs must capture the cast, refresh and complete update together. No optimizer, model or tuning default changed.

Testing used Torch 2.15.0+cu132, CuTe DSL 4.9 and SM120a with optimization level 3. In retained code the four-round collector used 30 registers per thread with no local memory. SASS contains 256-bit global loads, 128-bit stores, packed BF16 round-to-nearest conversions and VIMNMX.U16x2 reductions. Misaligned buffers use the ordinary copy and peak scan.

```bash
out=$(mktemp -d)
python -m benchmarks.probe_situ_cast "$out/cast_probe.json" 3 2 1 0
python -m benchmarks.compare_situ_step "$out/castphase.json" 3 6 1 0 2 --periods 4 --cast
python -m benchmarks.compare_situ_update "$out/castopt.json" 3 0 1 2 --cast
python -m benchmarks.score_nvfp4_goal "$out"
python -m pytest -q tests/test_situ_step.py
```
