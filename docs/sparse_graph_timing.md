# Matching autotuning to CUDA graph replay

The [H256 profile](sparse_qkv_norm.md) found a ranking reversal. The same
four shared MLP candidates were measured with direct launches and with
captured execution. Direct timing favored `per_matmul`. Graph timing
favored `vector_quad`. The resulting shared branch took 222 and 179 µs,
respectively, in two paired comparisons against the pinned vector recipe.

## Runtime results on RTX 5090

[Paired samples, trial counts and selected schedules](sparse_graph_timing.json)

Both runtime paths warmed outside the application graph. Each column
reports subsequent graph replay. Timing excludes the search itself.

| Workload | Direct-tuned | Graph-tuned | Throughput ratio |
|---|---:|---:|---:|
| QKV training, 8 trials per direction | 194.33 µs | 194.42 µs | 0.999× |
| QKV training, fresh process and reused cache | 192.34 µs | 193.05 µs | 0.999× |
| Shared H256 forward, 8 trials per mode | 303.77 µs | 37.05 µs | 8.200× |
| Shared H256 training, 8 trials per mode | 635.20 µs | 164.42 µs | 3.860× |
| Shared H256 training, quick budget | 635.32 µs | 164.42 µs | 3.862× |
| Shared H256 training, reused quick cache | 634.09 µs | 167.59 µs | 3.784× |

QKV used M/N/K = 7680/2304/768. Both searches selected `vector_quad`
backward and gave identical output, dX and dW. The timing difference
is negligible. The shared H256 fixture used D768, 7,680 tokens and
MXFP8 saved state on both sides. The direct runtime winner quantized
on chip for both forward projections. Replay selected prequantization
for both, with `per_matmul` gate backward. The shared branch output
matched and every measured gradient had relative L2 difference below
0.013%.

The quick time limit admitted four direct trials and eight graph trials.
We repeated the search in a new cache with a 120-second allowance for
eight actual trials per mode. Both completed eight, including the same
first four proposals. Adaptive later choices can differ. The speedup
reflects the difference between selected schedules on this fixture.
Compared with the earlier 178.31 µs pinned schedule, 164.42 µs is about
8% faster in separate runs. The 303M encoder has no shared branch.

## What each tuner times

| Scope | Timing path | Practical consequence |
|---|---|---|
| [Dynamic MXFP8 linear](../rtx/autotune/effort.py) | Host submissions by default. Forward and backward each accept graph timing. | Choose both when deploying the whole training step in a graph. |
| [Standalone GLU](../rtx/autotune/glu.py) | The forward batch is captured and timed by replay. | No change needed for graph timing. |
| [MXFP8 MLP](../rtx/autotune/mlp.py) | Explicit `autotune_` uses outer capture by default. First-hit tuning can measure selected direct execution or private replay. | Tune outside the caller's graph for the intended mode and gradient mix. |
| [Shared expert](../rtx/_mlp_autotune.py) | First hit traditionally measured direct submissions, even for a graph-bound caller. | Set `shared_measurement_mode="outer_capture"` at construction. |
| [Routed experts](../rtx/autotune/moe.py) and [routing](../rtx/autotune/routing.py) | Separate evaluators capture and replay complete component calls. | They do not include the shared branch. |
| [Attention plans](../rtx/autotune/attention_plans.py) | Pair captured baseline and challenger graphs over examples, with frequency-weighted savings. | Representative packed examples still matter. |

This is a source audit of those paths. Only the shared branch and dynamic
QKV comparisons below received new paired hardware timing. The fixed
NVFP4 expert schedule and QKV schedules in the convergence study stay
unchanged throughout all twelve training runs.

## Opt-in behavior

```python
policy = rtx.AutotunePolicy.preset(
    "quick", forward_measurement_mode="cuda_graph",
    backward_measurement_mode="cuda_graph",
)
qkv = rtx.MXFP8Linear(
    768, 2304, device="cuda", autotune="balanced", tuning_policy=policy,
)
moe = rtx.BalancedMoE(
    768, 60, 256, top_k=4, shared_hidden_features=256,
    shared_backward_state="mxfp8", shared_measurement_mode="outer_capture",
    autotune="quick", device="cuda",
)
```

Warm the intended forward and backward outside application capture.
This request changes how candidates are timed. It does not enable
automatic graphing or change who owns the captured step. It preserves
the trial cap, numerical recipe, routed tuner and saved-state policy.
A cache miss in graph mode cannot borrow an older host-timed winner.
The forward graph test poisons the output buffer and requires it to
match the directly validated forward result on replay.

## Reproduction

Use a clean directory per experiment and repeat the same command in a
fresh process with the same cache to check reuse. The benchmark controls
are quick tuning on both sides. The MLP test pins the same saved state.
The fixture comes from the [sparse profile](sparse_stack.md).

```bash
python -m benchmarks.bench_sparse_qkv --quick-cache "$OUT/linear-cache" \
    --compare-timing "$OUT/linear-cold.json"
python -m benchmarks.profile_sparse_shared --variant runtime_pair \
    --cache "$OUT/shared-cache" "$FIXTURE" "$OUT/shared-cold.json"
python -m benchmarks.profile_sparse_shared --variant runtime_pair --trials 8 \
    --cache "$OUT/fair-cache" "$FIXTURE" "$OUT/fair.json"
```

After tuning, both sides run under CUDA graphs with 16 samples per arm,
in the order ABBABAAB, BAABABBA, BAABABBA, ABBABAAB. Groups are separated
by four seconds. Samples average 96 QKV replays or 128 shared branch replays.
Throughput is the reciprocal of the median group time ratio. The selected
plans can change across runs, especially with a short time budget.
