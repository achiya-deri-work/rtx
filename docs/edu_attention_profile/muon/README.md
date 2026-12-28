# Exact Muon on packed Edu 1B

On RTX 5090 GPU 1 the optimizer took **39.28 ms** per update, down from
**39.84 ms** on [64b800c](../release_64b800c/README.md). The 0.556 ms
saving accounts for about 0.30% of the original training step.

| 80 steady updates | 64b800c | New schedules enabled |
|---|---:|---:|
| Model including table refresh | 147.656 ms | 147.350 ms |
| Optimizer including clipping and publication | 39.835 ms | 39.279 ms |
| GPU step | 187.491 ms | 186.629 ms |
| Wall time | 188.267 ms | 187.417 ms |
| Positions/s | 271,954 | 273,188 |
| Peak allocated including setup | 17.37 GiB | 17.37 GiB |
| Peak reserved including setup | 22.70 GiB | 22.70 GiB |

The wall throughput difference was +0.45% between sequential runs.
Model and host times also varied. The optimizer saved 0.60, 0.62, 0.62
and 0.38 ms in the four successive 20-update windows.

## What changed

The NVFP4 publisher for E100 H256 D1024 now offers three extra schedules.
One reads two vectors per lane and gives one-use BF16 gradient loads an
L2 evict-first hint. The other reuses retired shared memory panels to
write intermediate BF16 directions in aligned 16-byte stores. The third
combines both. No new global scratch or extra graph nodes are required.
The tuner chose both together with 16 trials and no rejected candidates.
All other selected schedules matched the baseline.

Gate and up remain separate matrices. The optimizer still performs five
full Newton–Schulz iterations per matrix with FP32 masters, FP32 momentum,
Nesterov and the previous clipping and update rule. Splitting a launch
into smaller batches of matrices leaves the orthogonalization axes intact.

## Training measurement

The local FineWeb-Edu trainer used the [release recipe](../release_64b800c/README.md)
with only the optimizer changes applied. Each update covers 51,200 positions,
12 layers, 100 routed experts, top four, 2,048 slots per expert, D1024 and
H256. Initial weights, order, all 96 batch and mask hashes, and sequence
pair counts matched. The timing excludes the first 16 updates, compilation,
tuning, validation and tracing. Neither run needed expert scale repair.

Exactness applies to the optimizer with identical input gradients.
The two training runs already had slightly different global gradient norms
before the first update (91.29879 and 91.30048). Mean training loss over the
last 20 updates was 2.3202 and 2.3250 respectively. This short run measures
performance only.

[Timing by update](updates.csv) · [Training metrics](metrics.csv) ·
[Phases](phases.csv) · [Components](components.csv) ·
[Operations](operations.csv) · [Individual trace samples](samples.csv)

The three paired traces cover p10, p50 and p90 attention work. Overlap
is apportioned among concurrent kernels. The attributed optimizer time
fell 0.542 ms. Momentum was charged 0.456 ms more while Gram, polynomial
application and reductions together were charged 0.894 ms less. These
attributions depend on overlap. The CUDA event around the entire update
is the primary measurement.

## Reproduce the expert update

Run `CUDA_VISIBLE_DEVICES=1 python -m benchmarks.benchmark_edu_muon`
on an idle RTX 5090. The benchmark checks each schedule on restored
private banks against serial Muon before timing 12 layers of synthetic
gradients. It advances shared optimizer state during the timed replays.
These events include the two packed weight orientations and exclude
model work, clipping and other optimizer groups.

| Schedule | First screen, median | [Standalone replay](replay.json), median |
|---|---:|---:|
| A · Earlier pipeline | 33.583 ms | 33.647 ms |
| B · Both changes | 33.070 ms | 33.102 ms |
| C · Gradient loads only | 33.142 ms | 33.188 ms |
| D · Vector stores only | 33.471 ms | 33.451 ms |

The two synthetic runs used different initial tensors. Within each run
the order was ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four seconds
between rounds and the C/D controls preceding each round. B beat A by
0.48–0.64 ms in each of the eight round medians. The primary benefit
came from the momentum kernel. Further subdivision of expert batches,
extra lookahead scratch and alternate Gram pipelines produced no
consistent advantage in screening.
