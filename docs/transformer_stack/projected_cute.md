# Projected CuTe attention and saved MXFP8 SwiGLU

19 December 2026 · working tree based on `34ed0ae` · two RTX 5090s · Torch 2.14.1+cu132 · CuTe DSL 4.7.0

[Measurements and calibration trials](projected_cute.json.gz) · [Driver](../../benchmarks/bench_projected_cute.py) · [Attention plans](../attention_autotuning/plans.md) · [MLP policy](../mxfp8_mlp.md)

The large block speedup comes primarily from fixing an expensive untuned
SwiGLU path. For a model already using fast MLP schedules, the attention
comparisons below are the relevant ones.

## Saved MXFP8 training

These Astral results compare the previous untuned configuration with
the new saved-product default and a calibrated projected attention plan.
Both arms save the MXFP8 gated product for down dW. The original arm uses
separate projections and the original panel plan. The new arm selected
combined QKV with CuTe in all three cases, including long queries first
for both causal cases. Each search took 13–15 seconds with existing
compiler caches. The tuner timed two other orders of the same lengths,
reversed and sorted, with an eight-plan limit. This tests a held-out order
within the same histogram.

| Block | Old p50 / p95 / p99 ms | New p50 / p95 / p99 ms | Paired speedup | Peak MiB | Max relative L2 |
|---|---:|---:|---:|---:|---:|
| 512, images, bidi MHA64 | 4.021 / 4.056 / 4.069 | 1.979 / 1.999 / 2.024 | 2.032× | 235.9 → 230.2 | 0.411% |
| 1024, text, causal GQA128 | 12.135 / 12.196 / 12.231 | 4.976 / 5.006 / 5.015 | 2.440× | 446.5 → 436.1 | 0.390% |
| 2048, text, causal GQA128 | 40.366 / 40.560 / 40.574 | 12.019 / 12.119 / 12.121 | 3.351× | 842.5 → 820.0 | 0.418% |

With the same CuTe attention on both sides, switching just the saved MLP
schedule at width 512 took **3.931 → 1.979 ms**. The old gate/up,
derivative recomputation and down projection repeatedly quantized operands
inside the GEMMs. These three kernels alone consumed about 2.27 ms in the
original 512 block and 32.4 ms at width 2048. The new schedule prepares
reused operands once and uses the aligned [training schedule](mlp_defaults.md)
for TMA stores and FP32 weight-gradient reductions. It also enables
[fused reblocking](saved_mlp.md) where supported. That last change alone
traded −1.0% to +1.1% in speed for 16.5, 35 and 78 MiB lower peaks at
widths 512, 1024 and 2048. All three timing changes were inside 2%.

This change applies to omitted configs with tuning off. Explicit schedules,
tuning decisions and the default choice of recomputation remain intact.
An already tuned saved MLP may use these optimizations today.

## Isolating CuTe

These pairs fix the combined QKV layout, BF16 projection arithmetic,
MXFP8 saved MLP schedule and residual paths. Only the attention plan
changes from `combined_qkv` to `combined_cute`. The first two rows
omit the MLP and both block norms.

| Scope | Width and pack | Triton ms | CuTe ms | Paired speedup | Peak MiB |
|---|---|---:|---:|---:|---:|
| Projected | 512 images, bidi MHA64 | 1.237 | 1.165 | 1.062× | 133.5 → 137.5 |
| Projected | 1024 text, causal GQA128 | 2.467 | 2.296 | 1.075× | 225.4 → 225.4 |
| Block | 512 images, bidi MHA64 | 2.137 | 2.066 | 1.034× | 230.2 → 230.2 |
| Block | 512 text, causal MHA64 | 2.144 | 2.088 | 1.027× | 230.2 → 230.2 |
| Block | 512 text, causal GQA64 | 1.852 | 1.797 | 1.030× | 216.7 → 216.7 |
| Block | 1024 text, causal MHA128 | 5.869 | 5.733 | 1.024× | 463.2 → 463.2 |
| Block | 1024 text, causal GQA128 | 5.164 | 4.984 | 1.036× | 436.1 → 436.1 |
| Block | 2048 text, causal GQA128 | 12.784 | 12.612 | 1.014× | 820.0 → 820.0 |

Image attention backward fell from 501 to 408 µs in the full block.
Writing directly into the joint gradient removed a 40 µs concatenation.
Each direct KV tile writes its own output rows. Ungrouped GQA still
reduces K and V in FP32 before converting them to BF16. All plans retain
FP32 dQ. The output projection derivative prepares dO, delta and dQ in one
launch. Inductor can release O before the attention gradient and schedule
the affine and log-gain reductions after the inverse prologue.
The remaining 4 MiB in the projected image pair comes from partials
overlapping the live backward operands. The full block has its peak elsewhere.

At width 2048 the four largest MLP kernels take over 5 ms. Attention
backward takes about 0.73 ms on the calibrated Astral run. The extra
attention work has limited leverage here. The 1.014× TUF result is inside
the 2% noise band. It repeats a 1.013× pair that overlapped a fan curve
adjustment. Use the repeat for comparisons. Each pair stays on one card.

## Standard recomputation

These pairs keep the standard recomputed SwiGLU on both sides. A uses
the ordinary separate-projection plan. B pins the same attention plans
selected in the saved-product study. Each pair ran on the TUF after the
fan curve change. These comparisons include the projection layout change.

| Block | Default ms | Selected plan ms | Paired speedup | Peak MiB |
|---|---:|---:|---:|---:|
| 512, images, bidi MHA64 | 2.165 | 2.081 | 1.040× | 244.2 → 245.7 |
| 1024, text, causal GQA128 | 5.518 | 5.232 | 1.055× | 463.1 → 467.1 |
| 2048, text, causal GQA128 | 12.972 | 12.636 | 1.026× | 876.0 → 882.0 |

Every group improved by at least 2.5%. The maximum relative L2 difference
was 0.418%. Packed training with recomputation is still the constructor
default. Projected attention requires a warmed tuner or an explicit plan
to select CuTe. The saved-product and recomputation tables used different
GPUs and cannot establish which storage policy is faster.

## Scope and reproduction

Each measurement covers one fullgraph Inductor forward and all input and
parameter gradients on 16,384 synthetic tokens. The image pack contains
16 sequences of 256–2304 tokens. The text pack contains eight sequences of
512–4096 tokens. Both use eight query heads, eight or two KV heads,
compact split-half RoPE, Q/K RMSNorm and learned query gains. Block
width sets the embedding and residual widths. Attention always projects
to eight times the head dimension. The SwiGLU hidden width is twice
the embedding width. Both block norms have FP32 affine parameters.

Each arm has 16 CUDA event samples over four replay groups,
`ABBABAAB`, `BAABABBA`, `BAABABBA`, `ABBABAAB`, with four seconds
between groups. Times are pooled medians with interpolated tail estimates.
Speedup is the reciprocal of the median group B/A ratio. The raw records
retain variation flags and individual kernel profiles. Peak means incremental
allocated memory during capture after warmup. Each tail estimate uses just 16 samples. The figures exclude persistent
model storage, compilation, optimizer, loss, data loading and distributed
training. Relative L2 compares the output and each gradient against the
other arm. The early saved-product comparisons passed the packed dO
buffer into the backward operator as E4M3 and viewed it as bytes inside.
The final dispatcher passes the byte view at the call site so PyTorch
can check mutations on the payload. The recomputation runs include
this ABI change. These measurements do not establish convergence or BF16 accuracy.

Run with one visible SM120 GPU. Each command writes a JSON record.
The tuned run also writes a sibling cache directory. Use a fresh output
stem to measure a new search.

```bash
python -m benchmarks.bench_projected_cute /tmp/projected.json
python -m benchmarks.bench_projected_cute /tmp/image.json --block
python -m benchmarks.bench_projected_cute /tmp/calibrate.json --block --base default --candidate tuned --mlp-a legacy
python -m benchmarks.bench_projected_cute /tmp/text.json --block --width 1024 --d 128 --kv 2 --causal --pack text
python -m benchmarks.bench_projected_cute /tmp/recompute.json --block --state recompute --base default
```

## Validation

Torch 2.14.1+cu132 and 2.15.0+cu132 each passed 187 attention, projection
and MLP regression tests plus 22 saved-product reblocking tests. Coverage
includes changing offsets during CUDA graph replay, empty slots, grouped
and atomic GQA backward, both projection layouts, frozen weights,
checkpointed normalization, phase-specific cache reloads and dispatcher
checks. Torch 2.15 stalled during cross-attention compilation with two
Inductor workers. The full rerun completed with
`TORCHINDUCTOR_COMPILE_THREADS=1`. The cause of the worker stall remains
unresolved. Torch 2.14.1 completed with two workers.
The [follow-up](qualification.md) reports the two fresh-cache reruns.

Compute Sanitizer memcheck reported zero errors in five targeted
projected tests on Torch 2.14.1 with CUDA 13.2 bindings. The original
environment produced driver API version errors on symbol lookup. The
rerun used matching bindings without changing the installed packages.

```bash
TORCHINDUCTOR_COMPILE_THREADS=1 python -m pytest -q \
    tests/test_projected_cute.py tests/test_projected_attention_plans.py \
    tests/test_mlp_training_policy.py tests/test_attention_plans.py \
    tests/test_mxfp8_self_attention.py tests/test_mxfp8_cross_attention.py \
    tests/test_mxfp8_cute.py tests/test_qk_mxfp8_encoder.py \
    tests/test_mlp_retention.py tests/test_saved_cute.py
python -m pytest -q tests/test_saved_reblock.py
```
