# Native MXFP8 attention output projection

On two local RTX 5090s with PyTorch 2.14.1+cu132, a pair of 151M encoder
runs showed no held-out penalty from using plain MXFP8 O for projection
and backward. The result covers one seed and 3,072 updates per model.
The four-layer image benchmark saved **31 MiB** of peak memory. Its
training step stayed within 2% of BF16 O when backward decoded O once.
Decoding independently inside each dW tile was slower.

## Usage

```python
cfg = rtx.MXFP8AttentionConfig(
    qkv_projection="combined",
    output_storage="mxfp8",
    max_extra_scratch_bytes=16 * 1024**2,
)
attn = rtx.MXFP8SelfAttention(
    512, config=cfg, device="cuda", autotune="balanced",
)
batch = dict(sin=sin, cos=cos, cu_seqlens=cu, max_seqlen=bound)
attn.autotune_(x, **batch)
y = attn(x, **batch)
```

The example uses pre-normalized input. For an input norm checkpoint and
fused residual, supply the unnormalized input and pass `checkpoint_norm=norm`
and `residual=x` to both calls. The returned tensor then includes the skip.

## Arithmetic and lifetime

* The [attention epilogue](../../rtx/kernels/qk_mxfp8_packed.py) encodes
  the FP32 value product directly. Each group of 32 adjacent channels
  within a token and head uses 32 E4M3 bytes and one E8M0 scale byte.
  No correction bytes are stored. This saves 48.44% of O.
* The [projection](../../rtx/kernels/qk_mxfp8_output.py) packs the BF16
  output weight once per call and multiplies the two MXFP8 operands with
  native block-scaled tensor-core instructions. It accumulates in FP32
  and returns BF16. A supplied residual is added before rounding.
  The projection weights remain ordinary model parameters. Replaying
  after an optimizer step repacks the updated weights.
* Backward uses a surrogate derivative. The dO producer uses the original
  BF16 weight, as in the baseline. It computes the softmax correction in
  FP32 from decoded O and decoded square-scaled dO. The output weight
  gradient uses BF16 dY and decoded O, preserving the feature-axis scales
  instead of quantizing O a second time along the token axis.
* The default dW path decodes tiles with FP32 accumulation. With enough
  scratch the [tuner](../attention_autotuning/plans.md) can try restoring
  O once during backward and reusing it for both the standard PyTorch BF16
  dW matmul and the softmax correction. The temporary costs two bytes per
  O element at bucket capacity. The dW reduction order can differ. The
  tuner compares every requested gradient with the tiled path and keeps
  its usual 0.005 relative L2 eligibility limit. In the warmed image
  example it selected this plan with maximum gradient difference 0.265%.

## Matched learning test

The [trainer](../../benchmarks/train_attention_convergence.py) used the
[151M packed masked-byte recipe](convergence.md), seed 841, separate QKV
projections and the default panel schedule. Each model saw 50,331,648
positions and 13,590,105 masked targets. The 3,072-step schedule warmed up
for 192 steps and cooled down over the last fifth. Initial weights, corpus,
validation masks and training streams matched by hash. All updates were
finite. The [scorer](../../benchmarks/report_attention_convergence.py)
reloaded and checked all 182 FP32 parameter tensors and AdamW states in
each checkpoint. Both models used MXFP8 attention internally.

| Training | Routine validation bits | Native holdout bits | Native accuracy | Holdout with BF16 O | Updates clipped |
|---|---:|---:|---:|---:|---:|
| BF16 O | 0.714846 | 0.766442 | 84.394% | 0.766442 | 14.23% |
| MXFP8 O and native projection | 0.717751 | 0.764199 | 84.425% | 0.764178 | 13.90% |

The small validation split favored BF16 O. On the reserved 512 windows
with 1,258,043 targets, native MXFP8 minus BF16 was −0.002243 bits per
masked byte. The paired 95% interval was [−0.003766, −0.000770] across
text blocks, conditional on these two trained models. It does not account
for seed variation. Scoring the MXFP8 checkpoint with BF16 O changed loss
by only −0.000021 bits. This experiment changes both O and the forward
weight operand. It cannot isolate their contributions. Training used the
tiled backward. The one-time restore option has step-level evidence only.

The reported allocator peaks were 5,835.9 and 5,696.4 MiB, respectively.
The 139.5 MiB difference equals 18 layers times 7.75 MiB per layer. These
runs used different GPUs, so their elapsed times are unsuitable for a
speed comparison.

## Interleaved forward and backward measurements

Each pair used one RTX 5090, identical inputs and weights, combined QKV
and 16,384 tokens. Each arm has 16 CUDA graph samples in the orders
ABBABAAB, BAABABBA, BAABABBA, ABBABAAB separated by four seconds. Times
are medians. The isolated layers used eager capture. The four-layer
stack used fullgraph Inductor, the explicit residual in both arms,
projection checkpointing and the [recompute MLP](saved_mlp.md).

| Workload | MXFP8 backward | BF16 O | MXFP8 O | Paired speedup |
|---|---|---:|---:|---:|
| Mixed images MHA64 | Tiled | 1.239 ms | 1.401 ms | 0.885× |
| Mixed images MHA64 | Restore once | 1.242 ms | 1.224 ms | 1.016× |
| Causal text GQA128 | Restore once | 2.586 ms | 2.533 ms | 1.021× |
| Four image blocks MHA64 | Tiled | 8.004 ms | 8.819 ms | 0.908× |
| Four image blocks MHA64 | Restore once | 8.016 ms | 7.927 ms | 1.011× |

Stack live memory fell from 363.5 to 332.5 MiB and peak from 468.5 to
437.5 MiB with either backward. The temporary did not increase the peak
in this case. Its lifetime and effect on peak depend on the workload.

**The stack failed the cross-precision gradient screen.** Output relative
L2 was 0.582%, and the largest gradient difference was 11.65% for the
final query log gain with either backward. The limit is 10%. Across 12
extra replays the maximum between-arm difference reached 12.04%, compared
with up to 3.75% within an arm. Treat these timings as diagnostic. The
learning test above is separate. The [four-bit reference](output.md)
is available for local precision comparisons. BF16 O remains the default.

## Reproduce

[Compressed results](native_output.json.gz) include both learning curves,
training history, held-out window scores, paired intervals, tuner trials,
raw timing samples and failed gradient screens. The training data and
checkpoints stay local. Use a new run directory and the prepared corpus
from the [encoder recipe](convergence.md).

```bash
for arm in reference output; do
    python -m benchmarks.train_attention_convergence --output study --arm "$arm" \
      --steps 3072 --interval 256 --seed 841
    python -m benchmarks.report_attention_convergence study --score-arm "$arm"
done
python -m benchmarks.report_attention_convergence study --candidate output

python -m benchmarks.profile_transformer_stack --attention-only --compare native \
  --pack images --attention-plan combined_qkv --candidate-plan combined_restore_o \
  --output images.json
python -m benchmarks.profile_transformer_stack --attention-only --compare native \
  --pack text --causal --kv 2 --d 128 --attention-plan combined_qkv \
  --candidate-plan combined_restore_o --output text.json
python -m benchmarks.profile_transformer_stack --compare native --pack images \
  --attention-plan combined_qkv --candidate-plan combined_restore_o \
  --save recompute --mlp-config saved-mlp-schedules/recompute.json \
  --checkpoint-projection --fuse-residual --output stack.json
```

Extract the [MLP schedule](saved_mlp.md#reproduce) before the stack run.
Omit `--candidate-plan` to test tiled dW. The stack benchmark writes
its diagnostics before raising on a failed screen.
