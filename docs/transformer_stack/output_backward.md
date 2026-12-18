# MXFP8 output projection backward on packed attention

18 December 2026 · RTX 5090 · Torch 2.14.1+cu132

**Keep the [existing restored-O backward](native_output.md) when using
MXFP8 O and enough scratch.** Neither experimental backward improved packed
image training. The causal text result depended on the traversal selected
by the tuner. Rescaling kept the byte encoder's AdamW update closer to the
control than square scaling did. Both alternatives remain benchmark-only.

## Three ways to consume O

All three arms store E4M3 O with one E8M0 byte per 32 channels, multiply
by dynamically packed MXFP8 output weights in forward, and accumulate
in FP32. Each keeps 33 bytes per 32 values of O. The study uses combined
QKV and the same attention, prologue, residual and checkpoint boundaries.

* **Restore** decodes O once to BF16, uses BF16 dY and decoded O for dW,
  and fuses the BF16 dO GEMM with dO packing, delta and dQ initialization.
* **Rescale** preserves the same row-scaled forward. Backward converts
  saved O directly into token-axis groups of 32 and encodes dY along
  that axis for native MXFP8 dW.
* **Square** chooses a shared scale per sequence-local 32 × 32 region
  inside the attention epilogue. It repeats scale codes along rows for
  the forward consumer and reuses the payload and scales for dW. It
  still pays for moving them to the linear kernel's transposed layout.

Both experiments use RTX's decomposed MXFP8 linear dO and dW kernels.
The dW reduction uses a device-side row map with zero padding for ragged
tails, even when a packed sequence starts halfway through a 32-row tile.
Both paths materialize BF16 dO, then encode it for attention backward,
compute delta from decoded O and decoded dO, and zero FP32 dQ.

## Equal tuning budgets

The [benchmark](../../benchmarks/bench_output_backward.py) shares the
same MXFP8 linear schedules between rescaling and square scaling. The
balanced linear search evaluated 16 candidates per shape with BF16 dW
disabled. The restore control uses its own fused dO kernel and cuBLAS dW.

Each arm then had **16 distinct whole-sublayer trials** per workload,
including the seed. First it searched the same legal attention panels.
Then it held the chosen panel fixed and searched the remaining projection
tiles. Images used eight panel choices and eight further projection tiles.
Text used seven and nine. The control varied fused dO tiling, staging and
warps. Both MXFP8 arms varied dO preparation and transpose tiles from the
same list. The tuner compared each trial against its own precision seed
at 0.5% relative L2 tolerance per tensor, using the RTX attention scoring
rule and a 2% minimum promotion threshold. No cross-precision comparison
selected a schedule. The compiled stack used the first block's selected
schedule for all four blocks.

Every final pair used identical inputs, weights and upstream gradients
on one GPU. Each arm has 16 CUDA graph samples in the orders ABBABAAB,
BAABABBA, BAABABBA, ABBABAAB with four-second gaps. Times are medians
in milliseconds for full forward and backward over 16,384 tokens.
Speedup is the reciprocal of the median paired group ratio.

| Workload | Candidate | Restore | Candidate ms | Speedup |
|---|---|---:|---:|---:|
| 16 packed images, bidirectional MHA64 | Rescale | 1.162 | 1.211 | 0.961× |
| 16 packed images, bidirectional MHA64 | Square | 1.161 | 1.203 | 0.961× |
| Four compiled image blocks | Rescale | 7.637 | 7.834 | 0.975× |
| Four compiled image blocks | Square | 7.641 | 7.815 | 0.978× |
| Causal packed text, GQA128 | Rescale | 2.430 | 2.378 | 1.022× |
| Causal packed text, GQA128 | Square | 2.426 | 2.413 | 1.007× |
| Same text, all using long-first traversal | Rescale | 2.377 | 2.374 | 1.001× |
| Same text, all using long-first traversal | Square | 2.378 | 2.410 | 0.987× |

The independently tuned text runs selected default traversal for restore,
long-first for rescale and smaller query tiles for square. Long-first
narrowly missed the promotion cutoff for restore. The shared traversal
control removes nearly the entire apparent rescale win.

On the image layer, [isolated stage timings](../../benchmarks/profile_output_backward.py)
put BF16 dO with preparation at 48 µs. MXFP8 dO including operand packing
took 68 µs, plus 16 µs for preparation. MXFP8 dW took 33 µs versus 42 µs
for BF16 dW, before the row map and two transposed operand packs. Square
reduced O packing from 12 to 5 µs. These are isolated warm component
medians, so they need not add up to the full-layer timings.

All three compiled stacks kept 332.5 MiB of forward state live. The study
wrapper moves the restore operation inside the benchmark backward, changing
compiler lifetimes. Measured transient peaks exclude warmed linear runners,
whose operand and workspace views total 41.8 MiB for the image geometry.
Neither experimental format saves additional O storage.

**Both compiled stacks failed the cross-precision gradient screen.** The
last query log-gain gradient differed by 12.45% for rescale and 11.12%
for square versus a 10% limit. Within-arm variations reached 4.36%.
Forward relative L2 was zero and 0.087%, respectively. These timings are
diagnostic. Early graph searches failed during replay, and early image and
text comparisons produced inconsistent repeated snapshots. Those timings were
discarded. The harness retains trial graphs through each search, checks
same-arm variation and supports replaying the chosen plans in a clean
process. Both single-layer rows use fresh-process replays.
The specific cause of the earlier failures remains unconfirmed. The
single-layer same-arm limit is 0.5% per tensor. The four-layer control
uses the existing 1% output and 10% gradient screen.

## Trained encoder

The [continuation](../../benchmarks/check_output_learning.py) starts each
arm from the same 151M MXFP8-O byte encoder and AdamW state after 3,072
updates. It uses the next 256 disjoint FineWeb-Edu windows, 4,194,304
positions, a fixed learning rate of 0.00003 and 15% masking. Batches
matched by hash and all final parameters and moments were finite. Each
score covers the same 314,566 masked targets in 128 reserved windows.
The learning runs use fixed schedules, independently of the timing search.

| Arm | Initial bits | Final bits | Final with restore | Final accuracy |
|---|---:|---:|---:|---:|
| Restore | 0.756387 | 0.735126 | 0.735126 | 85.038% |
| Rescale | 0.756387 | 0.735164 | 0.735164 | 85.060% |
| Square | 0.756608 | 0.735226 | 0.735174 | 85.047% |

For 16 batches we also reset weights and optimizer state before **each**
update. Median relative L2 differences over all parameters compared with
restore were as follows.

| Arm | Gradient before clipping | Applied AdamW update |
|---|---:|---:|
| Repeat restore | 1.66% | 1.07% |
| Rescale | 3.04% | 1.71% |
| Square forward, BF16 projection backward | 8.01% | 4.00% |
| Square forward and MXFP8 projection backward | 8.07% | 4.03% |

Changing forward scaling accounts for most of the observed square-path
difference. These short continuations share one checkpoint and seed.
They cannot establish long-run equivalence or stability from initialization.

## Reproduce

The [compressed evidence](output_backward.json.gz) includes per-trial results,
timing samples, linear configurations, replay controls, the continuation
histories and the independent update probes. Use an empty study directory
for fresh linear tuning. The stack uses the
[recompute schedule](saved_mlp.md#reproduce). The learning runs require
the original corpus and [output checkpoint](native_output.md#reproduce).

```bash
python -m benchmarks.bench_output_backward --output study --matched
python -m benchmarks.bench_output_backward --output study --matched --pack text --d 128 --kv 2 --causal
python -m benchmarks.bench_output_backward --output study --matched --mlp saved-mlp-schedules/recompute.json
mkdir replay
cp study/tune*.json replay/
python -m benchmarks.bench_output_backward --output replay --selections study/images.json
python -m benchmarks.bench_output_backward --output replay --selections study/text.json --pack text --d 128 --kv 2 --causal
mkdir control
cp study/tune*.json control/
python -m benchmarks.bench_output_backward --output control --shared-long-first --pack text --d 128 --kv 2 --causal
python -m benchmarks.profile_output_backward --output study
python -m benchmarks.check_output_learning --output study --checkpoint training/output/last.pt
python -m benchmarks.check_output_learning --output study --checkpoint training/output/last.pt --probe 16
```
