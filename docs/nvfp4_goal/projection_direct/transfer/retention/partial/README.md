# Saving a single column bank at D512 O, 4,096 tokens

Autograd saves references to X and W under the BF16-save policy. It makes no extra copy of either original. Forward packs the two row layouts for NVFP4. Backward creates independent column layouts for dW and dX from those originals. A tensor that would otherwise be freed stays live while saved.

| Columns saved | Original storage referenced | New saved storage | Change if W stays resident and X can be released |
|---|---|---:|---:|
| None | X and W | 0 | 0 |
| X | W | 1.125 MiB | −2.875 MiB |
| W | X | 144 KiB | +144 KiB |
| Both | Neither | 1.265625 MiB | −2.734375 MiB |

The [storage test](../../../../../../tests/test_projection_partial.py) checks the actual pointers, packed bytes and scale bytes in eager autograd. These numbers describe saved tensor storage. Peak allocation can differ when X is also used elsewhere or belongs to a larger view.

## Matched time against the original BF16 references

| HOME 5090 | Save X F / B / joint | Save W F / B / joint |
|---|---:|---:|
| [0](gpu0.json) | 0.823 / 1.092 / 1.009 | 0.826 / 0.999 / 0.953 |
| [0 reversed](repeat0.json) | 0.796 / 1.088 / 1.000 | 0.844 / 1.002 / 0.960 |
| [1 reversed](gpu1.json) | 0.772 / 1.013 / 0.948 | 0.931 / 0.998 / 0.986 |

The [CuTe probe](../../../../../../benchmarks/probe_projection_partial.py) assigns the dual-axis CTAs first and packs only rows of the other operand. The backward kernel packs only the missing bank alongside stochastic scale rounding. Each partial policy tries three and four stages with and without dependent launch. The reference tries both stages with dependent launch. All arms use the same three-stage cooperative dX, 64×64 dW and dW-first launch order.

The screen chooses by forward time. Packed bytes and scales were checked directly against the two-bank pack. The compiled candidates matched output, both gradients and the RNG state on changing draws for seeds 711–713. Each held-out comparison uses four interleaved groups of eight samples, four seconds between groups and 12 replays per sample. GPU 0's small X-only gain disappeared on reversal. Neither policy qualifies for automatic throughput selection. Keep the X-only implementation available for memory experiments in the benchmark.

```bash
out=$(mktemp -d)
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.probe_projection_partial "$out/gpu0.json"
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.probe_projection_partial "$out/gpu1.json" --reverse
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.probe_projection_partial "$out/repeat0.json" --reverse
python -P -m pytest -q tests/test_projection_partial.py
```
