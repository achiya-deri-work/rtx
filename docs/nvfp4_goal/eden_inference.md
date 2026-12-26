# Prepacking the training projections and dense SiTU for inference

[API](../inference.md#experimental-inference-snapshots) · [Extensive results](eden_extensive.json) · [Four trials](eden_inference.json) · [Schedule replay](eden_replay.json) · [Routed experts](frozen.md)

The experimental `EdenProjection` and `EdenSiTU` modules use the numerical
recipes of the 32M training study. The projections use fixed outer scales
of 2⁻⁷ for X and 2⁻¹⁰ for W. Dense SiTU uses dynamic 1×16 scaling. Preparing
a snapshot with `rtx.inference()` packs the weights once and drops the
backward state. The timed calls still quantize the inputs. The ordinary
NVFP4 weight-only linear in the [earlier study](README.md#packed-inference)
uses a different recipe.

## Extensive search

RTX 5090 GPU 0, D768, QKV width 2304, O width 768 and SiTU hidden width
1280. All times are median µs per CUDA graph replay. Each speedup uses
within-group medians. The first pair compares dynamic and frozen NVFP4.
The second pair uses prepacked MXFP8 as its control and remeasures frozen
NVFP4. No matching packed MXFP8 dense SiTU arm was timed here.

| Layer | Rows | Dynamic NV | Frozen NV | Gain | Packed MX | Frozen NV | Gain vs MX |
|---|---:|---:|---:|---:|---:|---:|---:|
| QKV | 128 | 8.192 | 6.142 | 1.334× | 8.185 | 6.135 | 1.334× |
| O | 128 | 8.192 | 4.130 | 1.984× | 12.310 | 4.116 | 2.991× |
| SiTU | 128 | 24.590 | 14.339 | 1.716× | — | — | — |
| QKV | 512 | 8.220 | 6.175 | 1.331× | 10.187 | 6.164 | 1.652× |
| O | 512 | 8.195 | 6.141 | 1.334× | 9.145 | 6.144 | 1.493× |
| SiTU | 512 | 24.740 | 14.368 | 1.722× | — | — | — |
| QKV | 4096 | 20.511 | 18.511 | 1.108× | 47.139 | 18.527 | 2.546× |
| O | 4096 | 12.310 | 12.309 | 1.000× | 20.501 | 12.299 | 1.666× |
| SiTU | 4096 | 56.021 | 45.109 | 1.237× | — | — | — |

Use **about 1.34×** for 512-row QKV on the second board. The four-trial
screen overstated that gain. We replayed three [stored MXFP8 schedules](eden_mx_schedules.json)
against the same cached NVFP4 plan in a fresh process on GPU 1. The NVFP4
plan reused the cache with zero new trials. All three MXFP8 schedules
produced identical results on the original input.

| Origin of MXFP8 schedule | MXFP8 µs | NVFP4 µs | Gain vs MX |
|---|---:|---:|---:|
| GPU 1 extensive | 8.222 | 6.154 | 1.336× |
| GPU 0 extensive | 8.230 | 6.153 | 1.338× |
| GPU 1 four trials | 14.355 | 6.164 | 2.329× |

A larger search budget helped MXFP8 substantially. The same schedule
also gave different timings on the two boards. Treat other single-board
ratios as measurements of these runs. None qualifies a training gate.

## Costs and checks

The extensive policy allowed 64 trials or 180 s. The frozen NVFP4 space
has four projection plans and eight SiTU plans at these shapes. The first
packed calls including search took 1.72–2.28 s for NVFP4 projections,
3.56–4.42 s for dense SiTU and 19.79–25.26 s for MXFP8 projections.
Snapshot preparation was separate. Preparing the first QKV and SiTU
snapshots took 582 and 317 ms including first-use setup. Later NVFP4
snapshots of these sizes took below 0.6 ms in this process. Preparing
QKV reduced persistent weight and buffer storage from 3,538,944 bytes
to 995,328 bytes vs 1,824,800 for MXFP8. These counts exclude workspace.

Both inputs matched the dynamic NVFP4 forward exactly, and changing the
input under graph replay reproduced each eager result. Synthetic relative
L2 against FP32 was 0.123 for NVFP4 projections, 0.0375–0.0377 for MXFP8
and 0.212–0.214 for NVFP4 SiTU. These are random BF16 inputs and weights
with seed 711. See the [learning comparison](matrix/README.md) for the
trained models.

Each pair uses ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four seconds
between groups and 64 replays per observation, 16 observations per arm.
The JSON includes the individual groups and timing percentiles.

## Reproduction

Run the first two commands in separate processes on the same GPU with
the same cache directory. Use a fresh directory for the extensive search.

```bash
out=$(mktemp -d)
python -m benchmarks.profile_eden_inference "$out/eden_inference.json" "$out/cache"
python -m benchmarks.replay_eden_inference "$out/eden_replay.json" "$out/cache" docs/nvfp4_goal/eden_mx_schedules.json
python -m benchmarks.profile_eden_inference "$out/eden_extensive.json" "$out/full" --rows 512 4096 128 --extensive
```
