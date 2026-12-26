# Does D512 O backward pay for forward column packing?

At 4,096 tokens on both HOME 5090s, **keep BF16 inputs and prepare columns in backward**. Preparing columns in forward cost 2.08–2.88 µs and recovered only 0.04–1.89 µs in backward. All 16 matched timing groups lost combined throughput. The experimental tuner now makes this decision from measurements per device and workload. The D768 case below shows why a blanket ban would lose performance.

## What can forward do for backward?

For Y = XWᵀ the gradients are dX = dY W and dW = dYᵀ X. Forward reads rows of X and W. The two gradient GEMMs reduce over tokens and output channels respectively. They need independently quantized columns of X and W. The row scales cover different groups. Reinterpreting those scales or transposing the row payload would change the arithmetic. The outer factors are fixed here, so caching those two constants would save no reduction. dY and its stochastic scale draws only exist in backward.

The [packer](../../../../../rtx/kernels/eden_direct.py) can use one BF16 read to emit both row and column layouts. Alternatively the gradient-scale kernel packs the columns from BF16 during backward. The [training tuner](../../../../../rtx/autotune/projection_phases.py) compares these two saved states.

1. Search the forward pack and product within each state. Each can choose its own legal tile, stage count, launch dependency and store schedule. A packer with extra work may need deeper buffering. There is no requirement to share a forward pipeline between states.
2. Search the two gradient tiles and their launch order separately with each winning forward fixed. Backward timing starts after forward has produced the saved tensors. All trials validate output and both gradients using identical random draws.
3. Measure the complete winning pair for each state. If packed columns win, disable them and replay the same dX, dW and stream order with the best ordinary forward. Accept the extra work only if its backward saving exceeds its forward cost and it beats both the matched control and the independently tuned BF16-save baseline on combined time. A faster independent dX alone cannot earn a slower forward.

A quick eight-trial search spends two forward and two backward proposals on each policy. A 16-trial search can cover four of each. Finalist checks are counted separately in `tuning_evidence`. Budgets below four stay with the ordinary save policy unless explicitly pinned. With one trial only the complete control runs. If the time budget expires mid-search, partial phase timings are labeled and cannot promote a new save policy. A phase with one proposal can retry once within the time limit when no timing qualifies. Rejected observations remain in the journal. Direct tuning uses cache revision 7.

### Extending the search

The next useful distinction is which operand is worth saving. At 4K D512, X has eight times as many elements as W. A packed column bank uses one four-bit value per element and one byte per 16 values. The X bank takes 1.125 MiB and only helps dW. The W bank takes 144 KiB and only helps dX. An X-only or W-only policy needs a corresponding backward path that skips exactly that pack. [Both partial policies](partial/README.md) were tested in a CuTe prototype. Neither produced a repeatable speedup across both cards.

A scales-only policy could save the selected column scales and skip the 4/6 fit in backward. It would still need BF16 values, a layout conversion and quantization. The fitter must actually be removed from the consuming kernel. A layout-only change belongs in this joint comparison only when it eliminates a read, shuffle or conversion in backward. Otherwise keep it local to its phase. For SiTU the equivalents are the saved preactivations, the post-gate operand for down dW and any factors used by the derivative. For MoE they also include the route order and inverse mapping. This implementation only changes the direct attention projection tuner.

## Results after phase separation

Each cell is packed-column throughput divided by BF16-save throughput with matched gradient kernels. The [search on GPU 0](search0.json) used eight proposals per workload. The [search on GPU 1](search1.json) used sixteen. Reusing the cache required zero new searches or finalist timings. The [compiled GPU 0](replay0.json) and [compiled GPU 1](replay1.json) checks used fresh draws after selection.

| Projection | GPU 0 F / B / joint | GPU 1 F / B / joint | Selected on both |
|---|---:|---:|---|
| 4K D512 O | 0.728 / 1.092 / 0.978 | 0.794 / 1.007 / 0.938 | BF16 saves |
| 4K D512 QKV | 0.869 / 1.056 / 0.997 | 0.880 / 1.055 / 1.000 | BF16 saves |
| 8K D768 O | 0.804 / 1.142 / 1.023 | 0.835 / 1.123 / 1.020 | Packed columns |

All eight D768 O groups improved. The added forward time was 4.46 and 3.61 µs, versus 5.94 and 4.85 µs saved in backward. At D512 O the GPU 0 eager joint screen alone favored packing, but the 2.03 µs backward saving fell short of the 2.56 µs forward cost. Compiled replay confirmed the rejection. QKV was close to tied, with two of four groups favoring either side on GPU 1. Only the packed arm's backward schedule is held fixed for this replay. On GPU 1 QKV that order differed from the best unprepared arm. This is an attribution check, not a claim of optimal tile selection.

## Earlier four-way comparison at 4K D512 O

Both arms use NVFP4 and the same fixed 4/6 arithmetic. The columns are additional layouts of the current inputs and weights for the two gradient GEMMs. The table compares the best forward schedules found for each save policy. Within a row, both arms use the same dX, dW, stream order and stochastic draws. This includes effects of the forward schedule required by each policy.

| HOME card | dX | BF16 saves F / B µs | Packed columns F / B µs | Added F µs | Saved B µs | Packed joint throughput vs BF16 saves |
|---|---|---:|---:|---:|---:|---:|
| [0](gpu0.json) | Plain | 8.213 / 24.765 | 10.885 / 22.876 | 2.672 | 1.889 | 0.975× |
| 0 | Cooperative | 7.945 / 24.652 | 10.829 / 22.776 | 2.884 | 1.876 | 0.977× |
| [1](gpu1.json) | Plain | 7.788 / 23.228 | 9.871 / 22.079 | 2.083 | 1.149 | 0.974× |
| 1 | Cooperative | 7.732 / 22.015 | 10.008 / 21.975 | 2.276 | 0.040 | 0.931× |

The reverse comparison holds forward fixed and switches dX. With BF16 saves, cooperative dX improved joint throughput 1.64% on GPU 1 in four of four groups. GPU 0 gained 0.13% and split two of four groups. Keep dX selectable. With prepacking, backward was essentially flat on both cards. The [earlier prepacked improvement](../README.md) compares with a slower version of prepacking. The faster BF16-save arm remains preferable.

Do not credit a backward gain to a forward change unless disabling that forward work under identical gradient scheduling loses the benefit. Require the joint comparison to win too. Apply this independently of the [MXFP8 phase targets](../../../checklist.md).

## Separate tuning and validation

Use `tune_direct_projection(x, w)` for automatic selection across saved states. The [tuner](../../../../../rtx/autotune/eden_projection.py) also accepts a forward objective. It checks forward and both gradients, then times only forward. Each small-shape replay contains four complete packs and products to reduce graph launch effects. Passing the selected tile back as `fixed_fwd` pins it during the gradient search. The cache distinguishes forward, joint and pinned timing. There is no change to the public layer defaults.

```python
from rtx.autotune.eden_projection import tune_direct_projection

forward = tune_direct_projection(x, w, objective="forward", prepack=False)
training = tune_direct_projection(x, w, fixed_fwd=forward.config.fwd, prepack=False)
```

The earlier four-way test screened six forward variants per save policy on each board, then eight training schedules with the BF16-save forward pinned. GPU 0 chose four-stage handoff and four-stage prepacked forward. GPU 1 chose three stages for both. Both chose three-stage cooperative dX, 64×64 dW and dW first. Each compiled combination matched plain dX with BF16 saves on output, dX, dW and RNG advancement for seeds 711–713.

The earlier [benchmark](../../../../../benchmarks/compare_projection_retention.py) measures separate fullgraph forward and backward captures, with 12 replays per observation. Each comparison uses ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps. GPU 1 reverses arm, comparison and capture order. Times are pooled medians. Throughput is the reciprocal median of within-group candidate-to-control time ratios. Independent phase medians need not sum to the joint median.

```bash
out=$(mktemp -d)
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.check_projection_phases "$out/search0.json" --budget 8
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.check_projection_phases "$out/search1.json" --budget 16
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.verify_projection_phases "$out/search0.json" "$out/replay0.json"
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.verify_projection_phases "$out/search1.json" "$out/replay1.json" --reverse
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.compare_projection_retention "$out/gpu0.json"
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.compare_projection_retention "$out/gpu1.json" --reverse
python -P -m pytest -q tests/test_projection_objective.py
```
