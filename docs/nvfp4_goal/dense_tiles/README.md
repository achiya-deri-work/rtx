# Dense SiTU backward with a 64-row transpose

The 4,096 × 512 × 1,280 training layer crossed 1.35× in both directions on both HOME 5090s. The old wide derivative was already fast enough in forward. Changing how the backward kernels transpose the saved operands saved another 3.5–3.7% of backward time.

| Tokens × input × gated | Rows × columns × threads | GPU | F / MXFP8 | B / MXFP8 | F+B / MXFP8 | B vs previous NVFP4 |
|---|---|---:|---:|---:|---:|---:|
| 4096 × 512 × 1280 | 64×32×128 | 0 | 1.682 | 1.376 | 1.473 | 1.036 |
| | | 1 | 1.714 | 1.388 | 1.489 | 1.039 |
| 8192 × 768 × 1536 | 64×64×256 | 0 | 1.799 | 1.501 | 1.592 | 1.027 |
| | | 1 | 1.782 | 1.506 | 1.589 | 1.029 |
| 2048 × 768 × 256 | 64×64×256 | 0 | 0.853 | 1.057 | 0.993 | 1.044 |
| | | 1 | 0.843 | 1.089 | 1.009 | 1.048 |

Each ratio is reference time divided by candidate time. Both larger cases passed every timing group. At 4K, even the slowest backward group reached 1.373×. The narrow 2K case still misses by 7.7 µs forward and 9.8 µs backward on GPU 0. See [phase percentiles](../scorecard.csv) and [coverage](../coverage.csv).

## Implementation and checks

The dense RHT16 path now shares the expert transpose implementation. Each CTA works on 64 rows and 32 or 64 channels, using 8 or 16 KiB of shared memory. A single grid handles both operands and the final stochastic gradient scales. It preserves the interleaved gate and up ordering and the independent signs on each contraction axis. Misaligned saved payloads use the previous kernel. Partial gradients retain their original paths.

The experimental SiTU tuner can choose the wide derivative with the new transpose as a bundle or vary the tile. The timing runs pin each plan. They do not establish how often the tuner finds it. The benchmark checks against a float reference and compares outputs, all three gradients and generator state to the prior NVFP4 implementation on three changed inputs. The NVFP4 comparisons were exact. The MXFP8 control uses MXFP8 throughout training. Both arms reuse the [previous schedule search](../densewide.json).

## Reproduction

From the repository root, set GPU to 0 or 1 and use a fresh output directory.

```bash
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=$GPU python -m benchmarks.probe_situ_dense_tile "$out/tile$GPU.json" 0 1 2
CUDA_VISIBLE_DEVICES=$GPU python -m benchmarks.probe_situ_dense_tile "$out/registered$GPU.json" 0 1 2 --registered
```

[Screen 0](tile0.json) and [screen 1](tile1.json) compare three thread and column combinations and two single-pair variants. The screen predates registration. The probe now uses the shared implementation. [Confirmation 0](registered0.json) and [confirmation 1](registered1.json) use the registered operator with the locked tile in `choice` added to the `nv` schedule as `joint_tile`. Only the confirmations enter the scorecard. Top-level groups compare with MXFP8. The nested `incumbent` groups use the previous NVFP4 plan in the reference slot.

Each pair uses ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four seconds between groups. Each arm has 16 observations of 16 graph replays. Percentiles describe those observation averages. The speedup is the reciprocal of the median of the group candidate/reference time ratios.

## Eight-trial search

[Search observations](search.json) record fresh searches with standard seed 0 and a second cache lookup. Use the inputs from `benchmarks.compare_situ_mx.inputs(shape)` and pass the three dense tensors to `tune_situ_eden(*args, batch_draws=True, rotation_size=16, output_dir=fresh_directory)` twice. The second call checked schedule equality and zero new trials. Both calls preserved the CUDA RNG state.

| GPU / shape | Initial F+B µs | Wide µs | Wide with 64-row tile and K128 down µs | Search s | Cache ms |
|---|---:|---:|---:|---:|---:|
| 0 / 4096 × 512 × 1280 | 171.06 | 152.43 | 148.46 | 16.75 | 9.92 |
| 1 / 8192 × 768 × 1536 | 394.07 | 375.64 | 369.21 | 16.92 | 9.65 |

Both searches found their winner on trial five. The largest relative L2 difference from the tuning reference was 1.52e-5 or less. These are in-search medians on eager graphs. The separate interleaved training comparisons above measure the speed targets. In the D512 schedule both dW kernels have explicit half tiles, which override the generic dW K setting.

## D512 projection transfer

[GPU 1 probe](jointproj1.json) used the prior winning schedules for the 4K QKV, GQA and O projections. Run `python -m benchmarks.probe_projection_tile "$out/jointproj1.json"` with GPU 1 visible. Only the joined transpose changes. For each alternative, outputs, both gradients and RNG state matched on three fresh inputs.

| Output width | B vs prior NVFP4 | F / MXFP8 | B / MXFP8 |
|---|---:|---:|---:|
| 1536 QKV | 1.044 | 1.437 | 1.152 |
| 768 GQA | 1.044 | 1.425 | 1.109 |
| 512 O | 1.061 | 1.171 | 1.183 |

Backward improved in all three cases. Each still misses 1.20×. The projection probe remains outside the scorecard and does not change the projection API.
