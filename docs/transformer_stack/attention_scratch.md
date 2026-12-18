# Packed attention graph pools and backward scratch

18 December 2026 · RTX 5090 · Torch 2.14.1+cu132 · [Raw observations](attention_scratch.json.gz)

## Varying image counts at a fixed token count

Reserve one offset buffer for the largest sequence count. Repeat the
final offset in unused slots to represent empty sequences. No pixel tokens
are padded. At 12 attention layers this saved **1,612 MiB** of private
CUDA graph pools at a replay cost below 1%.

| Layers | Three pools MiB | One pool MiB | 8 images ms, exact → padded | 16 images ms, exact → padded |
|---|---:|---:|---:|---:|
| 1 | 474 | 158 | 1.597 → 1.611 | 1.353 → 1.360 |
| 4 | 1,002 | 334 | 6.541 → 6.575 | 5.568 → 5.589 |
| 12 | 2,418 | 806 | 19.713 → 19.822 | 16.813 → 16.858 |

We summed CUDA allocator segment sizes belonging to the manual graphs.
The reference keeps three private pools for 8, 16 and 32 sequences. The
candidate replays one 32-slot graph. Both use 16,384 tokens, a 2,304
bound, bidirectional MHA64, combined QKV, row-scaled MXFP8 O, BF16
projection gradients and fused residuals. This stack contains attention
layers only. The saving depends on the number of graphs otherwise retained.

```python
# Allocate before capture and keep the buffer alive.
cu = torch.empty(33, dtype=torch.int32, device=x.device)

# Before capture or replay, stage valid int32 prefix sums on the same stream.
cu[:offsets.numel()].copy_(offsets)
cu[offsets.numel():].fill_(x.size(0))
```

Keep token count, bound, strides, precision and model fixed. Update the
inputs, RoPE positions and upstream gradients in place. Consume the
previous outputs before replay and keep offsets unchanged between
forward and backward. Include the empty slots in calibration samples.
The benchmark uses independent pools and tests returning to the first pack.

Manual forwards matched exactly. The single-layer gradient screen is
0.5% relative L2. Four layers exceeded that threshold. We used the
existing 10% transformer stack screen for multiple layers and measured
replay variation on the exact graph itself. At four layers the largest
padded difference was 1.58% versus 1.75% for exact repeat. At twelve
it was 5.04% versus 5.67%. These maxima across gradients and packs
cannot establish convergence.

We checked that Inductor recorded automatic CUDA graphs without skips.
For 12 layers and 16 images, automatic execution took 16.87 ms versus
16.86 ms for manual replay. At 12 layers the largest gradient difference
between modes was 6.38% and outputs matched exactly. These unpaired samples
are diagnostic. Automatic execution includes host dispatch of compiled
code while the manual graph captures eager execution.

## Reusing the K slice

With combined projections the attention kernel writes the gradient of
rotated K directly into the private BF16 K slice of the QKV or KV
gradient buffer. Each prologue program consumes both halves of a row
before replacing the row with the input gradient. GQA still reduces FP32
partials before the BF16 store. dQ remains FP32. Live forwards do not
share scratch.

| Compiled workload | Peak MiB before → after | Graph ms before → after |
|---|---:|---:|
| Image MHA64 attention | 150 → 134 | 1.218 → 1.220 |
| Causal text GQA128 attention | 233.38 → 225.38 | 2.553 → 2.550 |
| Images, 1 full block | 188.15 → 188.15 | 2.050 → 2.053 |
| Images, 4 full blocks | 474.65 → 474.65 | 8.169 → 8.186 |
| Images, 12 full blocks | 1,238.65 → 1,238.65 | 24.979 → 24.993 |
| Text, 4 full blocks | 841.84 → 841.84 | 19.565 → 19.564 |

Peak means incremental allocated memory above a warm model for one
forward and backward. Removing one BF16 key tensor reduces the isolated
attention peak. Full-block peak and saved state stayed unchanged. Both
arms restore O once. Full blocks use checkpointed projection inputs,
prequantized MXFP8 MLPs and saved MXFP8 gates. Live allocation growth
over five replays was zero. Outputs matched exactly. Isolated gradient
differences stayed below 0.02%. The largest full-stack difference was
6.84% at 12 layers.

## Reproduce

Each pair uses one GPU with 16 event observations per arm in ABBABAAB,
BAABABBA, BAABABBA, ABBABAAB order with four seconds between groups.
Times are pooled medians excluding staging, capture and optimizer steps.
Buckets use one replay per observation. Scratch uses two replays and
separate warm workers with the same seed. Set `BASE` to a checkout of
`6afea88`.

```sh
python -m benchmarks.bench_attention_buckets --depth 4 --automatic --output buckets.json
python -m benchmarks.bench_saved_activations attention --pack images --repeats 2 --reference-root "$BASE"
python -m benchmarks.bench_saved_activations packed --pack images --depth 4 --repeats 2 --reference-root "$BASE"
```
