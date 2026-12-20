# Training memory for packed transformers

19 December 2026 · SM120 · Torch 2.14.1+cu132 · two RTX 5090s

Start with selective checkpointing if the model is near its memory limit.
On the 307M encoder, keeping BF16 O and checkpointing both pre-norm
sublayers reduced allocated peak by 2.27 GiB at 16,384 tokens. Packing O
saved another 302 MiB. The causal decoder paid more in time for its
memory savings. Keep the existing MXFP8 path when it already fits and
throughput matters most. All options below are explicit.

[Measurements, paired groups, validation curves and run metadata](training_memory.json.gz)

## Applying the options

Include normalization, activation casts and the consumer in the same
checkpoint. Otherwise the projection gradient can keep the normalized
activation alive. Compile the enclosing block with static shape metadata.
Choose attention and MLP schedules ahead of time.

```python
from torch.utils.checkpoint import checkpoint
import rtx

def run_sublayer(fn, x):
    return checkpoint(fn, x, use_reentrant=False,
                      context_fn=rtx.mxfp8_checkpoint_contexts)

def block(x, attention_sublayer, mlp_sublayer):
    x = x + run_sublayer(attention_sublayer, x)
    return x + run_sublayer(mlp_sublayer, x)
```

The policy keeps the outputs of the native CuTe attention operator,
including packed Q/K/V, scales and softmax statistics. It also keeps
explicitly saved gated MLP products. Other operations can be recomputed.
This policy targets these specific operators. A different attention
backend can replay the full sublayer. Avoid in-place updates inside the
checkpoint. The [benchmark block](../../benchmarks/packed_training_memory.py)
has no dropout and disables RNG preservation.

* To retain BF16 O use the default output storage. For row-scaled O set
  `rtx.MXFP8AttentionConfig(output_storage="mxfp8")`. CuTe normalizes O in
  FP32 and stores 32 E4M3 values with one E8M0 scale directly from registers.
  The output projection uses MXFP8 O and dynamically packed weights.
  The residual stream stays BF16. Backward uses the original BF16 weight
  for dO and decoded O for dW and the softmax correction. dQ still accumulates
  in FP32. The tuner can compare direct decoding to a temporary BF16 O
  under the [existing scratch allowance](../attention_autotuning/plans.md).
* For the MLP use `backward_state="recompute"` or explicitly save the
  product with `backward_state="mxfp8"`. The latter saves one gate
  recomputation at the cost of a live activation per layer.
* To trade overlap for lower peak scratch, pass the result of
  `rtx.training_memory.shared_mlp_config(tokens, width, hidden, out_features)`
  to `rtx.mxfp8_mlp` with recomputation. Import the helper from
  `rtx.training_memory` and call it before compilation. The two backward
  products reuse buffers sequentially and quantize separately along their
  required axes. Unsupported schedules raise an error.

## Allocated peak

Each cell is GiB allocated at the peak of a warmed training step including
optimizer state. The image batch has 16 images and 16,384 tokens. The byte
batch has four 2,048-token sequences. The screens use separate processes.
The timing comparisons below use one device per pair.

| Mode | O | MLP | Checkpoint | Encoder | Decoder |
|---|---|---|---|---:|---:|
| `bf16` | BF16 | BF16 | off | 15.36 | 10.35 |
| `saved` | BF16 | saved MXFP8 | off | 9.48 | — |
| `recompute` | BF16 | recompute | off | 8.94 | 6.86 |
| `packed_saved` | MXFP8 | saved MXFP8 | off | 9.18 | — |
| `packed` | MXFP8 | recompute | off | 8.65 | — |
| `selective_saved` | MXFP8 | saved MXFP8 | selective | 6.91 | — |
| `selective` | BF16 | recompute | selective | 6.67 | 5.34 |
| `reuse` | BF16 | shared scratch | selective | 6.54 | — |
| `selective_o` | MXFP8 | recompute | selective | 6.38 | 5.35 |
| `reuse_o` | MXFP8 | shared scratch | selective | 6.24 | 5.27 |
| `norm` | BF16 | recompute | full sublayers | 5.70 | — |

The full checkpoint reruns expensive operations. Its encoder screen took
195.5 ms against 168.1 ms for recomputation without a checkpoint. On the
decoder, packing O reduced live storage after forward from 4.98 to 4.80 GiB
at 8,192 tokens, but the backward peak barely moved.

## Paired step time

Each pair uses identical weights and synthetic inputs on the same card.
A is the reference and B is the selective checkpoint candidate. CUDA events
cover forward, loss, backward, clipping, fused optimizer and clearing
gradients. The learning rate is zero and optimizer state is reset outside
the events. The repeated block is compiled fullgraph with fixed shapes
and CUDA graphs off. The model entry, loss and optimizer run eagerly.
Compilation, data loading and validation are excluded.

| Task | A | B | Median A / B (ms) | Speedup A/B | Group latency ratios B/A |
|---|---|---|---:|---:|---|
| Encoder | bf16 | selective | 202.41 / 167.55 | 1.206× | .828, .829, .830, .830 |
| Encoder | recompute | selective | 161.11 / 167.71 | 0.960× | 1.041, 1.043, 1.042, 1.039 |
| Encoder | bf16 | selective_o | 203.14 / 170.11 | 1.194× | .837, .838, .838, .836 |
| Encoder | recompute | selective_o | 160.84 / 169.49 | 0.950× | 1.051, 1.053, 1.055, 1.052 |
| Decoder | bf16 | selective_o | 116.55 / 96.19 | 1.211× | .826, .826, .826, .825 |
| Decoder | recompute | selective_o | 91.67 / 96.61 | 0.949× | 1.052, 1.055, 1.056, 1.051 |

The order was `ABBABAAB → BAABABBA → BAABABBA → ABBABAAB` with four seconds
between groups and 16 timed steps per arm. Speedup uses the reciprocal of
the median of four group latency ratios. All groups agreed on direction.
The largest spread of group ratios was under 0.006. Individual timings
exceeded the 2% variation screen for at least one arm in every pair except
decoder BF16. The archive retains those flags, samples, order summaries
and device observations. These pairs compare against the PyTorch BF16
varlen training stack and the existing MXFP8 stack. They measure whole
steps, including the different MLP paths.

## Capacity

Each entry is a fresh process with the PyTorch allocator limited to
the budget minus 1 GiB **before** loading the model. The footprint adds
the higher of warmup and measured peak reserve to the larger external
device-memory snapshot before and after timing. This includes cached
allocator blocks. The external snapshots can miss transient peaks.
All capped runs completed three warmups and 16 synchronized steps with
one compiled block graph and zero allocation retries during timing.

| Budget (GiB) | Images | Encoder footprint (GiB) | Encoder k tokens/s | Sequences | Decoder footprint (GiB) | Decoder k tokens/s |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 16 | 7.65 | 96.6 | 7 | 7.75 | 88.7 |
| 12 | 32 | 11.39 | 99.5 | 18 | 11.00 | 90.3 |
| 16 | 52 | 15.64 | 101.1 | 30 | 15.37 | 89.0 |
| 24 | 64 | 18.22 | 101.4 | 48 | 21.56 | 89.3 |
| 32 | 64 | 18.22 | 101.4 | 64 | 27.27 | 89.5 |

The image packs average 1,024 tokens per image with mixed grids of
256–2,304 patches, a bound of 4,096 and a compact remainder for the
52-image case. They use `selective` with BF16 O, plus shared scratch
(`reuse`) at 8 GiB. Decoder packs use `selective_o` with 2,048 tokens per
sequence. These are **largest tested fits** within the capped grid. Both
layouts have a 64-sequence API limit. The 32 GiB encoder entry reuses
the 24 GiB run because it already reached 64. Intermediate batch sizes
may also fit. All speeds are those of a 5090. The capacity tests use
resident synthetic batches, excluding dataset caches, input prefetch,
distributed buffers and compilation on other GPUs. The real image
training study keeps a separate GPU image bank and has a higher peak.

For a different objective, the offline selector can prefer the smallest
footprint within 2% of the best throughput on this grid. It then selects
16 images at 8 GiB and 32 images at every larger budget. It selects seven
decoder sequences at every budget. More capacity can increase the
microbatch substantially without materially improving tokens per second.

## Short training checks

The encoder is a 13-layer, width-1,536 ViT with 24 heads of width 64
and 307,062,200 parameters. The decoder has 16 layers, width 1,536,
12 query heads, three KV heads of width 128 and 321,313,984 parameters.
Both use pre-RMSNorm, Q/K normalization, compact RoPE, a learned query gain
and width-3,072 SwiGLU. Weights use truncated normal initialization
(0.02 standard deviation, two-sigma bounds) and both residual projections
are scaled by the inverse square root of twice the depth.

Each row trained for 600 updates from the same initialization per task,
with matching input-order digests, FP32 parameters and fused AdamW
(0.9, 0.95), weight decay 0.05 on matrices, clip norm 1, 75-step warmup
and cosine decay to 10% of peak. Peak LR was 0.0002 for Imagenette and
0.00015 for FineWeb bytes. Image training used 0.1 label smoothing and
variable patch grids. The byte loader split documents at 2,048 tokens
and masked the final prediction of each segment. Validation used 3,925
images and 196,472 non-ignored byte targets. Common BF16 evaluation
runs the trained weights through the same BF16 implementation.

| Task | Mode | Validation loss | Accuracy | Common BF16 loss | Common BF16 accuracy |
|---|---|---:|---:|---:|---:|
| Imagenette | bf16 | 1.3837 | 53.04% | 1.3837 | 53.04% |
| Imagenette | recompute | 1.3899 | 53.10% | 1.3898 | 53.07% |
| Imagenette | selective | 1.4058 | 52.25% | 1.4057 | 52.15% |
| Imagenette | selective_o | 1.4075 | 52.08% | 1.4072 | 52.08% |
| FineWeb | bf16 | 1.5559 | 54.00% | 1.5559 | 54.00% |
| FineWeb | recompute | 1.5474 | 54.28% | 1.5469 | 54.30% |
| FineWeb | selective_o | 1.5504 | 54.08% | 1.5498 | 54.08% |

The encoder difference between the two selective runs was seven images.
The roughly one-point gap against the existing MXFP8 path deserves
a multi-seed repeat before changing any defaults. One seed and 600
updates cannot establish final convergence or separate numerical drift
from run-to-run variation. The shared scratch and saved MLP variants
received gradient and memory checks only.

## Reproduce and select a plan

Run on a clean SM120 GPU. Use one process per memory measurement. Keep
the same software, model, input generator and device. The following
example includes only schedules with BF16 O and recomputed SwiGLU.

```bash
export CUDA_VISIBLE_DEVICES=0
mkdir -p measurements
for mode in recompute selective reuse
do
    python -m benchmarks.packed_training_memory vit "$mode" 16384 "measurements/$mode.json"
done
python -m benchmarks.tune_training_memory measurements/*.json --reserve-mib 256 --tolerance 0.02
python -m benchmarks.packed_training_memory lm selective_o 14336 verify.json --budget-gib 8 --steps 16
python -m benchmarks.train_memory_budget vit "$IMAGENETTE_ROOT" selective vit.json
python -m benchmarks.train_memory_budget lm "$FINEWEB_NPY" selective_o lm.json
```

For paired comparisons put the GPU benchmarking skill's `paired_bench.py`
on `PYTHONPATH` and run
`python -m benchmarks.compare_training_memory vit 16384 pair.json --reference recompute --candidate selective`.
The other scripts do not depend on that skill.

The selector accepts only supplied rows. Pass in configurations that
meet your quality requirements. It rejects mismatched devices, versions,
model initialization, input hashes at the same token count, allocator
retries and duplicate mode/size pairs. It reports both the throughput
choice and the largest measured fit. Use the same selector from Python
for other workloads.

```python
from rtx.autotune import TrainingMeasurement, select_training_plan

rows = [
    TrainingMeasurement(name, tokens, footprint_bytes, tuple(step_ms))
    for name, tokens, footprint_bytes, step_ms in approved_measurements
]
plan = select_training_plan(rows, budget_bytes=12 << 30,
                            reserve_bytes=256 << 20, throughput_tolerance=0.02)
```

The default chooses the highest median throughput. A 0.02 tolerance
chooses the lowest footprint within 2% of that throughput. A miss returns
`None`. This selection runs outside compilation. It never launches a trial,
changes model arithmetic or silently adjusts the batch. If the microbatch
changes, account for gradient accumulation and optimizer scheduling.

## Regression coverage

The targeted SM120 suite passed 52 tests on Torch 2.15.0+cu132. The
broader Torch 2.14.1+cu132 suite passed 207 tests. Both included
`test_training_memory.py`, `test_cute_packed_output.py`,
`test_projected_cute.py` and `test_qk_mxfp8_output.py`. Checks covered
a skipped backward, changing device offsets with a static graph, packed
output storage and gradients, CUDA graph replay, cross-attention,
frozen weights and scratch-budget boundaries. The broader run also
covered existing CuTe kernels, projection plans, output gradients,
cross-attention and the self-attention frontend. Both runs emitted
warnings. Performance and training measurements used Torch 2.14.1 only.
