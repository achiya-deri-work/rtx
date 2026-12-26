# Last-use cache hints in H128 backward

Standalone prototype on HOME 5090s. This changes only the L2 policy on the FP32 dY load in ScatterRow and on dZ and saved gate/up loads in CorrectedDerivative. It uses the same `createpolicy.fractional.L2::evict_first` hint as the forward weight study. This can make more room for packed operands. The timing test does not establish that cache placement caused the measured differences.

[GPU 0](gpu0.json) · [GPU 1](gpu1.json)

Both arms run dynamic square-weight NVFP4, paired_fma and joint scatter. The raw records use mx for the unhinted control and nv for the hinted candidate. Neither is an MXFP8 measurement. Each shape uses the joint scatter plan with only the adjoint set to paired_fma. Output, four gradients and CUDA RNG were checked for equality on three changing draws. Timings use the [same full-layer paired protocol](../README.md#full-layer), reversing capture and shape order on the second device. The [registered follow-up](../../last_use/README.md) compares against full MXFP8. To regenerate this earlier prototype, apply the [reverse patch](../../last_use/before_stream.patch) in a scratch copy first.

| GPU | Experts | Tokens | F | B | F+B | B wins | F+B wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 36 | 7,680 | 0.9985× | 1.0027× | 1.0015× | 4/4 | 4/4 |
| 0 | 64 | 4,096 | 1.0062× | 1.0214× | 1.0155× | 4/4 | 4/4 |
| 0 | 32 | 8,192 | 1.0013× | 1.0058× | 1.0044× | 4/4 | 4/4 |
| 1 | 32 | 8,192 | 0.9935× | 1.0164× | 1.0094× | 4/4 | 4/4 |
| 1 | 64 | 4,096 | 1.0175× | 1.0225× | 1.0202× | 4/4 | 4/4 |
| 1 | 36 | 7,680 | 1.0129× | 1.0067× | 1.0087× | 4/4 | 4/4 |

The clearest opportunity is E64 at 4,096 tokens, with 2.14–2.25% faster backward on both boards. Forward code is identical. Cache state across consecutive training updates and clock variation can affect that interval too. The 8K E32 and E36 effect sizes are less consistent.

## Reproduction

The [generator](make_cache_probe.py) emits standalone scratch copies of two kernel modules with the load hints. [The harness](cache_pair.py) substitutes those classes only during compilation and graph capture for the candidate.

```bash
out=$(mktemp -d)
probe=docs/nvfp4_goal/paired_fma/cache
python "$probe/make_cache_probe.py" "$out"
export PYTHONPATH="$out:$PWD:$PYTHONPATH"
CUDA_VISIBLE_DEVICES=0 python "$probe/cache_pair.py" 0 "$out/gpu0.json" 1 6 0
CUDA_VISIBLE_DEVICES=1 python "$probe/cache_pair.py" 1 "$out/gpu1.json" 0 6 1
```
