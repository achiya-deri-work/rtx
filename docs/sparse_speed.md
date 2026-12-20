# Sparse MoE step time and optimizer precision

20 December 2026 · [Original profile](sparse_moe_profile.md) · [Timing samples and training curves](sparse_speed.json.gz)

On one RTX 5090, the optimized FP32 AdamW recipe took **24.38 ms** per
captured step, down from **33.44 ms**. Storing the two expert moments in
BF16 lowered the time to **22.90 ms**. Both paths retain NVFP4 expert
forward, MXFP8 backward, BF16 model weights for the experts and FP32
master weights. The router keeps its BF16 projection with FP32 output,
FP32 Sinkhorn exponentials and FP32 saved history.

This is the 302.6M parameter byte encoder with 38.4M active parameters,
eight D768 blocks and SwiGLU experts. The routing pool spans 15 × 512
tokens with 60 experts, top four, 512 slots per expert and H256.
The optimized update is specific to the study trainer. Use
`--execution wide` to keep FP32 optimizer state or `--execution compact`
to test BF16 expert moments. The default remains `reference`.

## Five changes tested in order

Each row is a fresh paired comparison. Times are medians in milliseconds.
The third change stays experimental and is excluded from rows four and five.

| Change | Compared recipes | Before | After | Speedup |
|---|---|---:|---:|---:|
| 1. Cache Sinkhorn column inputs and split the output pass | reference → columns | 33.38 | 29.27 | 1.141× |
| 2. Collect weight maxima during writeback | columns → scales | 29.53 | 29.26 | 1.009× |
| 3. Compute route gradients while packing expert gradients | scales → dot | 29.01 | 28.92 | 1.003× |
| 4. Read BF16 gradients directly and fuse expert AdamW with writeback | scales → fused | 28.99 | 24.98 | 1.160× |
| 5. Parallelize the radix histogram scan | fused → wide | 25.25 | 24.66 | 1.024× |
| Store only expert moments in BF16 | wide → compact | 24.40 | 22.88 | 1.066× |
| Direct comparison with FP32 state | reference → wide | 33.44 | 24.38 | **1.371×** |
| Direct comparison with mixed state | reference → compact | 33.44 | 22.90 | **1.460×** |

The two largest savings came from repeated reads in the column kernels
and extra gradient and parameter copies. The small effects under 2% need
confirmation on other shapes.

* **Sinkhorn.** On uniform shards, each thread retains 16–128 shifted
  values across the maximum and exponential sum. The output pass uses
  more blocks while preserving the reduction tree. For 7,680 × 60, a
  column pass fell from 57.31 to 6.19 µs forward and 36.90 to 6.18 µs
  backward. The five isolated shapes matched the existing FP32 results
  exactly. No polynomial exponential approximation was needed.
* **Weight scales.** During master-to-model writeback, each warp writes
  one BF16 absolute maximum per 128 weights. The next forward reduces
  these small buffers. Refresh them whenever changing weights outside the
  optimizer. The trainer builds them after model initialization or loading.
* **Route gradient.** On the fourth encoder block, the expert
  forward and backward fell from 682 to 665 µs. Output, input gradient
  and both weight gradients matched exactly. The route gradient relative
  L2 difference was 9.44e-8. The extra code saved under 0.1 ms across
  the training step, so it remains a benchmark option.
* **Update.** A separate norm reduction reads the graph-owned BF16 expert
  gradients with FP32 arithmetic. A single expert update applies clipping,
  AdamW, model writeback and peak collection. Non-expert updates use
  PyTorch AdamW. This assumes one static graph, no microbatch accumulation,
  aligned dense expert tensors, all experts updated every step, global
  clipping at 1, betas 0.9/0.95, epsilon 1e-8 and matrix decay 0.1.
  The controlled 32-step FP32 test matched PyTorch's fused AdamW masters
  and both moments exactly across clipped and unclipped updates.
* **Hard routing.** The 1,024-thread radix variant reduced the isolated
  7,680-row quantile from 26.65 to 12.32 µs. Tests cover ties, tails and
  extreme ranks. Both router variants are available to the
  [routing autotuner](balanced_router.md), with fallback for ineligible shapes.

## Measurement method

Torch 2.15.0+cu132 and CuTe DSL 4.9 on RTX 5090. Direct timings used a
single GPU and the trained seed 841 checkpoint after 12,000 steps.
Full-graph compilation and separate CUDA graphs for model and optimizer
were warmed before timing. Each replay includes forward, loss, backward,
clipping, the AdamW update and weight writeback. The learning rate stays
at zero to hold weights fixed. Batch transfer, validation and logging
are excluded. The eight replay batches matched loss exactly in every
pair. Whole-model relative gradient L2 differences were below 0.62%.
These checks include replay variability and do not measure the effect
of persistent moment rounding on training.

After five warmups per arm, CUDA events timed two replays per sample,
16 samples per arm. The four groups were ABBABAAB, BAABABBA, BAABABBA
and ABBABAAB with four seconds between groups. Speedups use paired group
medians with the direction adjusted for arm order. The archive retains
individual samples, gradients' relative differences and training logs.

## Fresh training with BF16 expert moments

The compact update reads BF16 first and second moments, promotes them
to FP32 and uses freshly computed FP32 moments for the current step.
Rounding happens when storing them for the next step. This saves four
bytes per expert parameter, or 1.055 GiB across the 283.1M expert
parameters. Non-expert state stays FP32. The compact test uses a separate
PyTorch reference that rounds persistent moments after each update.

Each run trained for 1,024 updates (7,864,320 byte tokens). Within each
seed, the report checks initial parameter fingerprints, scheduler settings,
corpus and offset hashes, mask stream digests and the validation fingerprint.
Validation covers 32 batches. Lower bits per masked target is better.

| Seed | Execution | GPU | Bits/target | Accuracy | k tokens/s | Peak allocated GiB |
|---|---|---:|---:|---:|---:|---:|
| 841 | reference | 0 | 1.64798 | 67.27% | 221.6 | 6.071 |
| 841 | wide | 0 | 1.65754 | 67.19% | 303.5 | 4.991 |
| 841 | compact | 1 | 1.65212 | 67.46% | 328.7 | 3.929 |
| 842 | wide | 1 | 1.66233 | 66.98% | 308.9 | 4.991 |
| 842 | compact | 0 | 1.66475 | 67.23% | 322.6 | 3.929 |
| 843 | wide | 0 | 1.65878 | 67.03% | 303.7 | 4.996 |
| 843 | compact | 1 | 1.65505 | 67.19% | 327.6 | 3.934 |

Throughput is the median of 32-step training windows after step 96.
Peak PyTorch allocation is measured after graph warmup. The two RTX
5090s swapped assignments for seed 842. Use the single-GPU timings above
for speedup claims.

Across three seeds, mean validation bits were **1.65955 wide** and
**1.65731 compact**. Compact was lower on two seeds and higher on one.
The original trainer was measured only on 841, where it had the lowest
bits. These short runs show no consistent early penalty from moment
rounding. They leave long-run convergence and other model sizes open.

## Reproduce

Use fresh output directories and the corpus described in the
[training study](sparse_mlm.md). Set `CHECKPOINT` to the 12,000-step
NVFP4 SwiGLU checkpoint for seed 841. The training command initializes
a new model and only the replay benchmark reads that checkpoint.

```bash
export CUDA_VISIBLE_DEVICES=0 CUTE_DSL_USE_EXTENSION_COMPILER=1
Q=./sparse-speed-study
mkdir -p "$Q"
python -m benchmarks.sparse_speed --checkpoint "$CHECKPOINT" \
  --arms reference compact --output "$Q/stepall.json"
python -m benchmarks.train_sparse_mlm "$Q/compact841" swiglu \
  --execution compact --steps 1024 --seed 841 \
  --eval-every 256 --log-every 32 --save-every 1024
```

Repeat with the recipes and seeds in the table. The
[report generator](../benchmarks/sparse_speed_report.py) lists the eight
paired timing filenames and checks the order, sample counts, loss and
gradient differences. It also reads the isolated runs from
`sparse_column_check` (col.json), `sparse_dot_check` (dot.json, requires
a frozen expert fixture), `sparse_quantile_check` (quantile.json) and
`sparse_update_check` (update1.json). Run
`python -m benchmarks.sparse_speed_report "$Q" docs/sparse_speed.json.gz`
to regenerate the archive. It contains no model or corpus tensors.

## BF16 and MXFP8 transfer

[Measured samples and training logs](sparse_speed_transfer.json.gz) cover
the same encoder on two RTX 5090s. Each comparison uses one device and
the corresponding format's trained seed 841 checkpoint. BF16 used GPU 0
and MXFP8 used GPU 1. Compare the two columns within a row. Different
devices and weights preclude ranking expert formats by these numbers.

| Expert format | Expert AdamW moments | Original step | Optimized step | Paired speedup |
|---|---|---:|---:|---:|
| BF16 | FP32 | 39.51 ms | 30.69 ms | **1.287×** |
| BF16 | BF16 | 39.52 ms | 29.20 ms | **1.354×** |
| MXFP8 | FP32 | 33.83 ms | 25.11 ms | **1.347×** |
| MXFP8 | BF16 | 33.84 ms | 23.63 ms | **1.432×** |

Both `wide` and `compact` use cached Sinkhorn columns, parallel radix
selection and the fused expert update. BF16 and MXFP8 skip the NVFP4
peak buffers and warp reductions. Their expert GEMMs, activation storage
and router precision stay fixed. Across eight replay batches per pair,
loss matched exactly. Maximum whole-model relative gradient L2
differences were 0.26% for BF16 and 0.57% for MXFP8.

Two additional experiments were timed separately.

* With MXFP8 saved gate/up activations and expert outputs, fusing
  route-gradient partials into backward preparation took 25.14 → 25.02 ms
  (1.005×). This remains an optional tuning candidate. Both main MXFP8
  measurements above use separate route-gradient calculation.
* An experimental BF16 gather and combine rewrite took 30.71 → 30.68 ms
  (1.001×). The maximum full-model gradient difference rose to 6.20%.
  The rewrite was discarded. BF16 retains the compiler-visible operations.

These times cover the static sparse encoder with two flattened parameter
banks per block. The public `BalancedMoE` layer also offers native routing
through `backend="bf16"` and `backend="mxfp8"`. Users retain control of
their optimizer. The study trainer can update individual routed matrices
of a `VirtualLayer` while keeping them separate. That layout issues more
launches and has no measured speedup here. The constrained router uses
a different transport algorithm.

### Short training check

Fresh runs used seed 841, 256 updates, matched initialization and masks,
and a nonzero learning rate. These are checks for update errors and
memory use. They cannot establish convergence equivalence.

| Experts | Execution | Bits/target | Median k tokens/s | Peak allocated GiB |
|---|---|---:|---:|---:|
| BF16 | reference | 2.42115 | 191.3 | 6.224 |
| BF16 | wide | 2.42590 | 245.5 | 5.163 |
| BF16 | compact | 2.41461 | 256.5 | 4.102 |
| MXFP8 | reference | 2.41865 | 223.6 | 6.023 |
| MXFP8 | wide | 2.41848 | 300.7 | 4.967 |
| MXFP8 | compact | 2.41732 | 317.2 | 3.902 |

The three runs per format shared a process in reference, wide, compact
order. Peaks use PyTorch allocations after warmup and can include
retained compiler allocations. Throughput uses five 32-step windows
after step 96. The longer paired timing protocol above is the basis
for speedup estimates.

To reproduce, point `STUDY` to the original precision study with
`841/{bf16,mxfp8}/latest.pt`. Choose a free GPU for each format.
Run the following once with `fmt=bf16` and once with `fmt=mxfp8`,
using the same output root.

```bash
mkdir -p "$Q"
for execution in reference wide compact; do
  python -m benchmarks.train_sparse_mlm "$Q/final/${execution}841" "$fmt" \
    --execution "$execution" --seed 841 --steps 256 --eval-every 128 \
    --save-every 256 --log-every 32
done
for execution in wide compact; do
  python -m benchmarks.sparse_speed --precision "$fmt" \
    --checkpoint "$STUDY/841/$fmt/latest.pt" --arms reference "$execution" \
    --output "$Q/$fmt-reference-$execution.json"
done
if [ "$fmt" = mxfp8 ]; then
  python -m benchmarks.sparse_speed --precision "$fmt" \
    --checkpoint "$STUDY/841/$fmt/latest.pt" --arms wide saved_dot \
    --output "$Q/mxfp8-wide-saved_dot.json"
fi
```

The commands start fresh processes to avoid retained memory between runs.
After both formats finish, run
`python -m benchmarks.sparse_speed_report --transfer "$Q" docs/sparse_speed_transfer.json.gz`.
The report checks paired configuration, training stream, replay loss,
gradient differences, interleaving order and sample counts.
