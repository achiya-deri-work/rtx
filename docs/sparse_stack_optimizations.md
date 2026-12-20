# Faster backward and routing on the 303M encoder

[Paired samples, route fingerprints and trace totals](sparse_stack_optimizations.json)

The [original profile](sparse_stack.md) identified three targets. We changed
all three without changing the training precision recipe. The reference was
a copy of the working RTX package immediately before these changes. It
included the in-progress sparse training code.

## Measured impact

The paired run used one RTX 5090, Torch 2.15.0+cu132, the seed 841 update
12,000 checkpoint and FineWeb. Each batch contained 15 bidirectional
sequences of 512 tokens. The eight D768 blocks used 12 attention heads,
MXFP8 attention output storage and top-4 routing over 60 H256 experts.
Experts used hybrid NVFP4 forward, MXFP8 backward and saved BF16 activations.

| CUDA graph replay | Reference | Updated | Throughput ratio |
|---|---:|---:|---:|
| Forward and backward | 17.575 ms | 16.852 ms | 1.043× |
| Including optimizer and scale refresh | 22.280 ms | 21.563 ms | 1.033× |

The full step moved from 344.7k to 356.2k tokens/s. The peak allocated
memory during replay stayed at 3,871,376,384 bytes. Each process held one
warmed, fullgraph-compiled model. CUDA events timed 12 replays per sample,
16 samples per arm. Groups ran ABBABAAB, BAABABBA, BAABABBA and ABBABAAB,
with four seconds between groups. All four full-step ratios fell between
1.0330× and 1.0334×. The paired reference differs from the earlier
standalone 22.812 ms run. The table uses the contemporaneous reference.

A separate run of the comparison script reproduced the gain at 22.285
versus 21.565 ms for the full step and 17.582 versus 16.857 ms for the
model. All 100 changing batches matched on assignment digests across all
eight layers, per-layer repair counts, loss and correct-token count.
The sample file stores these common checks once. A denotes the reference
and B the updated tree. The first run also contains the gradient checks.

## What changed

Mean kernel times below sum all eight blocks on the frozen final batch.
Each Nsight Systems trace contains five graph pairs. The trace captures
conditional repair iterations. Separate runs measured end-to-end timing.

| Operation | Before, ms | After, ms |
|---|---:|---:|
| P0 output projection dW | 1.066 | 0.707 |
| P1 capacity repair including quota, proposals and checks | 1.367 | 1.268 |
| P1 column quantiles | 0.449 | 0.398 |
| P2 gather and pack dY and X | 0.668 | 0.668 |
| P2 route weight gradient | 0.618 | 0.300 |
| Expert down and gate/up dW combined | 0.646 | 0.716 |

**P0.** For uncorrected packed O at width and embedding 768, at least
4,096 tokens and complete 128-token tiles, dW uses 32×64×128 tiles with
two stages. The FP32 reduction stays within a single CTA. The original
tile matched the new output byte for byte. Restoring dense O first took
55 µs in a standalone screen, but required 11.25 MiB at 7,680 tokens
and the ordinary BF16 matmul changed the gradient.

**P1.** The cached 128-thread, eight-item early-exit schedule now scans
radix bins in a warp. Source selection resets all counts before source
marking counts target proposals. Target marking applies accepted proposals
directly. This takes ten launches per round, down from twelve. Across 43
rounds, the full trace fell from 2,005 to 1,919 kernels. The 1,024-thread
column selector increments shared bins directly. Recovering unique keys
early in the column selector showed little benefit at this shape.

**P2.** For D768, 512 slots and top-4 on the standard NVFP4 backward
path, compute the route gradient immediately after preparation using the
validated token index. The saved expert output, FP32 dY and warp reduction
order stay unchanged. The explicit partial-dot and fast-backward options
retain their own schedules. A fused version that swept the width in
32-column tiles matched all outputs but took 125 µs against 109 µs for
the previous pair in a frozen block test. It was dropped. Across the
whole trace, routed experts fell from 4.813 to 4.635 ms. The smaller
net gain includes the slower weight gradients and other neighboring kernels.

## Scope and reproduction

The learning rate was zero throughout. This measures replay throughput
and numerical agreement at a trained checkpoint. It does not establish
long-run convergence. Across eight batches the median relative L2 gradient
difference was 0.732%, compared with 0.724% between two reference replays.
The individual kernel tests require exact results, including tied proposals,
overflow segments, uneven token counts and padded expert slots.

Use one idle GPU and a compatible reference package tree. The comparison
checks the assignment digest, repair counts, loss and hits before timing.

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_sparse_stack \
  --checkpoint "$CHECKPOINT" --reference-root "$REFERENCE_ROOT" \
  --output comparison.json
python -m pytest -q tests/test_sparse_stack_kernels.py
```
