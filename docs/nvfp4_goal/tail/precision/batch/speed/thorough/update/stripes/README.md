# 32K D512 QKV projection

[Screen](screen.json) · [All schedules](schedules.csv) · [Transfer](transfer.json) · [Phase medians and tails](directions.csv) · [Complete step](step.csv)

Both boards clear the QKV targets using the same K256 schedule with 12 adjacent output-channel tiles per stripe. The first board searched the schedule. The second received that winner without tuning and started with NVFP4. Both time the [same fused prenorm and QKV problem](../../directions.md) with the original tuned MXFP8 control. The phase ends at the BF16 projection output. Rotary and attention are separate.

| RTX 5090 | Forward | Worst group | Backward | Worst group | F+B |
|---|---:|---:|---:|---:|---:|
| GPU 0 | 1.393× | 1.379× | 1.472× | 1.470× | 1.455× |
| GPU 1 | 1.409× | 1.387× | 1.453× | 1.448× | 1.444× |

On GPU 0, the earlier wide-store schedule at stripe 1 gave 1.304× forward. A preliminary [K256 run](k256.json) at stripe 1 with a 64-register prenorm cap gave 1.327×. In the controlled forward screen with the original uncapped prenorm, K256 went from 93.59 µs with one tile to 89.58 µs with twelve. The final paired result gave 90.44 µs NVFP4 versus 125.64 µs MXFP8.

## Complete Muon step

The [53-update replay](lt/d512-m32-0.json) reached 1.329× against MXFP8, with 1.327× in the weakest group. Median step times were 64.03 ms for MXFP8 and 48.18 ms for NVFP4. Both arms reproduced their previous initial state, all 53 scores, final model and optimizer state and final RNG, using the same solver. The previous [full step](../README.md) measured 1.325× at 63.46 ms and 47.88 ms. Both absolute times rose slightly in the new process, so the higher ratio alone does not establish an additional end-to-end speedup.

## What changed

For 32,768 tokens, 1,536 output channels and 512 input features there are 256 × 12 output tiles of 128 × 128. The previous dense schedule visited all 256 token tiles for a single 128-channel weight tile before advancing to the next weight tile. The winning schedule visits all 12 weight tiles for one token tile first. This shortens the distance between uses of the same packed activation rows. The hypothesis is improved cache reuse. The timing experiment does not measure cache counters. The same physical operand buffers and scale layouts feed the tensor cores.

The [screen](../../../../../../../../../benchmarks/compare_d512_stripes.py) varied the K128, K256 and wide-store pipelines and all six divisors of 12. Each candidate reproduced the previous BF16 output byte for byte. Each forward measurement followed a replay of the original backward to approximate cache pressure. After warming, six shuffled rounds each averaged 12 samples. The fastest median entered the standard four-group comparison with separate fullgraph forward and backward captures. The [second-board test](../../../../../../../../../benchmarks/check_d512_stripes.py) compared the selected NVFP4 output, input gradient, affine gradient, weight gradient and CUDA RNG state against the previous NVFP4 path on original, fresh and partially zeroed inputs. These all matched byte for byte.

This is a shape-restricted experimental search. Keep the standard dispatch unchanged. The [longer learning runs](../learning/README.md) use the earlier QKV schedule.

## Reproduction

Use the [same environment](../../README.md#reproduce) with the archived selection for transfer. Each driver requires a fresh output path. To evaluate another selection, run in a separate worktree with the new screen and transfer files under their archived names.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_d512_stripes /tmp/screen.json
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.check_d512_stripes /tmp/transfer.json
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_d512_stripes /tmp/qkv-step.json
python -m benchmarks.report_d512_stripes
```
