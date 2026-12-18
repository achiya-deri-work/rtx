# Long attention backward and combined QKV

The [direct dV follow-up](direct_qkv.md) supersedes the original copy
path and promotes projection checkpointing to the module API. The
measurements below describe the earlier implementation.

18 December 2026 · local RTX 5090s · SM120 · Torch 2.14.1+cu132

For encoder training the best change depended on sequence length. At 8K,
reordering packed backward made the four-layer stack **1.037×** faster.
At 256 tokens, combining QKV made it **1.067×** faster. Both changes were
flat on mixed images with 64-wide heads. The [tuner](../attention_autotuning/plans.md)
selected the corresponding plan in each of these three cases and loaded
each winner from disk in a fresh module. Untuned execution stays on the
original schedule.

## What changed

* **Long backward** (`local_dkv`, plan 12) computes dV and dK before
  building the transposed fragment for the FP32 dQ atomic update. Nearby
  workers handle two sequences for even batches or one for odd batches.
  The schedule skips offset reads only when total tokens fill every slot
  at a bound divisible by 64. Otherwise it reads the current offsets on
  the GPU. It uses the existing linear workspace. Search includes it for
  bidirectional D64 backward with a bound above 2,048.
* **Combined QKV** (`combined_qkv`, plan 13) concatenates the three
  BF16 weights per call. One linear produces Q, K and V. Their packers
  read views with a wider token stride. Prologue backward writes Q/K
  gradients into a shared buffer and copies dV in the same launch.
  One GEMM computes dX and one computes dW. Autograd splits dW across the
  original parameters. Optimizers and state dictionaries keep their keys.
  The BF16 QKV activation goes out of scope after packing. Backward saves
  the packed operands and the combined weight when dX needs it.

With `qkv_projection="auto"` these are independent trials in the existing
search budget. To pin the layout on a supported layer use

```python
layer = rtx.MXFP8SelfAttention(
    512, num_kv_heads=8, device="cuda",
    config=rtx.MXFP8AttentionConfig(qkv_projection="combined"),
)
```

Combined projection requires Q/K normalization, output reconstruction and
fixed RoPE tables if provided. Use `"separate"` to exclude it. The default
`"auto"` respects input-state and learned-table configurations. Both
plans preserve BF16 projections, square MXFP8 scaling and FP32 dQ.

## Training measurements

All pairs compare against the same RTX schedule 8 seed. A layer includes
attention, Q/K normalization, RoPE, learned query gain, all projections,
dX and parameter gradients. Layer timings use eager CUDA graphs. The stack
uses four fullgraph Inductor blocks with residuals, layer norms and MXFP8
MLPs, then manual CUDA graph replay. Both time forward plus backward.
Neither includes an optimizer, graph setup or first-hit search.

| Pack | Change | Layer ms A → B | Layer speedup | Stack ms A → B | Stack speedup |
|---|---|---:|---:|---:|---:|
| 4 × 4096 MHA64 | Long backward | 2.406 → 2.343 | 1.026× | 12.704 → 12.451 | 1.020× |
| 2 × 8192 MHA64 | Long backward | 4.192 → 4.034 | 1.038× | 20.070 → 19.404 | 1.037× |
| 4 × 4096 GQA64 | Long backward | 2.213 → 2.117 | 1.042× | — | — |
| Mixed images MHA64 | Long backward | 1.278 → 1.279 | 0.997× | — | — |
| Mixed images MHA64 | Combined QKV | 1.206 → 1.205 | 1.001× | 8.191 → 8.222 | 0.998× |
| Mixed images MHA128 | Combined QKV | 3.338 → 3.215 | 1.036× | 23.313 → 23.122 | 1.011× |
| 16 × 256 MHA64 | Combined QKV | 0.236 → 0.217 | 1.082× | 1.936 → 1.814 | 1.067× |
| 16 × 256 MHA128 | Combined QKV | 0.732 → 0.704 | 1.040× | — | — |
| 16 × 256 causal GQA64 | Combined QKV | 0.191 → 0.167 | 1.147× | — | — |
| Packed causal text GQA64 | Combined QKV | 1.026 → 0.988 | 1.040× | — | — |
| Packed causal text GQA128 | Combined QKV | 2.610 → 2.487 | 1.048× | 20.042 → 19.819 | 1.015× |

Unmarked packs are bidirectional. MHA uses 8 Q and 8 KV heads. GQA uses
8 Q and 2 KV heads. Mixed images have 16 sequences of 256–2,304 tokens.
Text has eight sequences of 512–4,096 tokens. All except the 256-token
cases total 16,384 tokens. Each pair holds inputs, weights, upstream
gradient and MLP schedule fixed. A and B each have 16 observations in
ABBABAAB, BAABABBA, BAABABBA, ABBABAAB order with four seconds between
groups. Times are pooled medians. Speedup is the reciprocal of the median
of the four group B/A ratios. Compare within a row. Clocks were free to
vary. These synthetic results do not establish a gain over FA2/FA4 or
the best previously tuned plan.

## What the profiles show

Nsight Compute on one MHA64 8K backward launch per arm recorded 2.699 →
2.536 ms, 6.72 GB L2 traffic in both, 98.80 → 98.85% L2 hit rate and
255 registers per thread in both. Active warps stayed near 15.8% and DRAM
throughput near 3% of peak. These observations support changing work order.
They give little evidence of reduced data movement. The 8K result includes
the new uniform shortcut for two slots.

Short exploratory screens of full attention used eight alternating pairs.
At 8K, two, four and eight FP32 dQ partitions with a separate reduction
gave 0.978×, 0.949× and 0.890×. TMA Q/dO loads gave 0.855×. At 4K,
four-warp 64-key and 128-key tiles gave 0.761× and 0.817×. These variants
were discarded. Two other experimental capture sequences hit invalid
accesses during GEMM replay. The cause remains unresolved. Neither
experimental schedule is included. Compute Sanitizer memcheck reported
zero errors replaying the retained 4K GQA64 sequence including both new plans.

For mixed MHA64, Nsight Systems counted 214 → 182 launches in the stack.
Projection GEMMs and split reductions fell from 2.108 to 2.058 ms.
QKV formatting rose from 0.292 to 0.361 ms, mostly in the paired
backward kernel, and four weight concatenations took 0.009 ms. Residual
and normalization kernels stayed near 0.485 ms. These summed durations
can overlap. Eliminating the dV copy would address a measured remaining
cost. A wider fused buffer would need another lifetime and aliasing check.

| Mixed MHA64 stack | Live after forward | Peak allocated |
|---|---:|---:|
| Separate | 428 MiB | 533.0 MiB |
| Combined | 435 MiB | 540.0 MiB |
| Combined with projection checkpoint | 363.5 MiB | 468.5 MiB |

These are allocator deltas above warmed inputs and parameters. In the
[benchmark](../../benchmarks/profile_transformer_stack.py), checkpointing
wraps the **input LayerNorm and combined projection together** so the
linear can recover the normalized input in backward. Eager saved-storage
accounting removed four 16 MiB inputs. The compiled pair took 8.229 →
8.248 ms (0.999×). This experiment stays in the benchmark because it spans
the caller's normalization boundary. Checkpointing the norm alone would
still let the linear retain its output.

## Numerical scope

Every listed paired forward matched exactly. Across isolated layers the
largest per-tensor relative L2 difference was 0.036% for long backward and
0.409% for combined QKV. With the incoming Q/K/V gradients fixed, comparing
dX to a single FP32 contraction gave 0.282–0.285% for three separate
projections and 0.166% for one combined projection across six cases.

Across four layers the gradients can diverge more as quantization and
atomic accumulation feed subsequent backward operations. Over 12 replay
comparisons, the median worst-tensor relative L2 for short MHA64 was
7.21% between plans versus 0.97% and 0.42% within each arm. Mixed MHA64
gave 3.58% between plans versus 2.42% and 2.33% within arms. The stack
screen checks for gross errors. The tuner applies the stricter 0.5%
threshold to the individual layer. No training convergence was measured.

## Reproduce

[Raw pairs, counter values, traces, screening samples, tuner trials and source hashes](attention.json.gz)
include `fullbwd` and `fullqkv` keyed by pack, D, KV heads and causal flag,
plus `short128` and `checkcli` for the two supplemental short cases. Stack
records are `four`, `eight`, `mix`, `wide`, `short`, `text` and `norm`.
`pinned` and `normmem` measure the combined stack allocations.
`screening` holds raw alternating A/B pairs. The study used isolated
copies based on 249d1ca with the saved activation work. The hashes cover
the final attention implementation and reproduction tools.

Extract the [MLP schedules](saved_mlp.md) for the 16,384-token D64 cases.
Use `--prequant --save recompute` for the other stack cases. The stack
uses seed 913 and the layer uses 513 with upstream seed 7319.

```bash
python -m benchmarks.profile_transformer_stack --pack outlier --attention-only \
  --compare attention --candidate-plan local_dkv --output layer.json
python -m benchmarks.profile_transformer_stack --pack outlier --save recompute \
  --mlp-config saved-mlp-schedules/recompute.json --compare attention \
  --candidate-plan local_dkv --output stack.json
python -m benchmarks.profile_transformer_stack --pack text --causal --kv 2 --d 128 \
  --prequant --save recompute --compare attention --candidate-plan combined_qkv --output text.json
python -m benchmarks.profile_transformer_stack --pack images --attention-plan combined_qkv \
  --mlp-config saved-mlp-schedules/recompute.json --save recompute --compare checkpoint --output norm.json
```

Use `--checkpoint-projection` in place of `--compare checkpoint` to measure
the second arm's allocation. For traces or counters use the [profiling
commands](README.md) with the same fixed `--attention-plan` per arm.
