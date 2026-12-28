# Packed Edu 1B routed expert backward

The balanced optimizer search selected two changes together at 2,048 slots
per expert. Routed backward dropped **26.07 → 23.75 ms** across 12 layers.
Throughput rose **1.08%** for the complete training step. Both arms used
the [fused attention gradient](inverse.md) and [router repair](repair.md).

| Mean over updates 17–96 | Previous winner | New winner |
|---|---:|---:|
| Model including table refresh | 149.68 ms | 147.65 ms |
| Optimizer | 39.85 ms | 39.87 ms |
| GPU step | 189.53 ms | 187.53 ms |
| Wall time | 190.31 ms | 188.28 ms |
| Positions/s | 269,028 | 271,928 |
| Peak allocated | 17.39 GiB | 17.37 GiB |
| Peak reserved | 22.72 GiB | 22.70 GiB |

These were separate sequential runs on RTX 5090 GPU 1 using PyTorch
2.15.0+cu132. The new plan ran first. The same 96 batches, initial
weights and training seed were used for the 12-layer D1024 model with
100 experts, H256, top four and 51,200 tokens per step. Both runs used
the same joint forward launch (eight warps), Muon schedule, attention
schedule and other optimizer selections. The previous search was replayed
with the joint launch pinned to match the new run. The only selected
routed plan differences were the derivative schedule and the input tile.
Validation, startup, profiling and checkpoints are outside steady timing.
Four consecutive 20-step windows gained 1.17%, 1.24%, 1.04% and 0.86%.

## What changed

The old hidden GEMM wrote a 200 MiB FP32 intermediate before starting
the SiTU derivative and route dot. The new schedule consumes ten complete
experts at a time on the same stream and reuses 20 MiB of scratch.
No expert or scale stripe is split. The 180 MiB reduction is local to this
operation. Peak allocated memory across the model fell only 19 MiB.

The second choice packs the gate/up weight-gradient operand directly from
the saved token order with the existing 64-slot, 64-channel, 256-thread
transpose. The old plan used the 32x16 pack. Both choices preserve the
directional 1x16 weight fits, FP32 hidden gradients, original SiTU
divisions, route gradients and stochastic draws. The optimizer tries
both changes separately and together within the existing trial budget.
The combined plan won trial index 2 of 16 measured, with no rejected
candidates. Search-disabled execution keeps its original plan.

| Three additional traces, 12 layers | Previous ms | New ms |
|---|---:|---:|
| Routed forward | 10.646 | 10.640 |
| Hidden gradient GEMM | 2.816 | 1.938 |
| SiTU derivative and route dot | 4.362 | 3.293 |
| Gate/up gradient packing | 3.520 | 3.106 |
| Gate/up input-gradient GEMMs | 4.140 | 4.204 |
| Gradient combine | 1.025 | 1.022 |
| Gate/up weight-gradient GEMM | 2.127 | 2.113 |
| **All routed backward, including down and gather** | **26.071** | **23.746** |

The traces cover p10, p50 and p90 attention work. The timing above
includes every panel launch. Shortening the producer-to-consumer distance
is consistent with cache reuse. No hardware cache counters were collected.

## Compiled expert comparison

Median backward time in µs for one routed layer with a balanced synthetic
permutation, prepared weights, BF16 upstream gradient and token saves.
Each column uses the same forward and 64-channel dX scratch schedule.
The best observed speedup is relative to A.

| Slots/expert | A previous | B both | C panels | D tiled pack | Best |
|---:|---:|---:|---:|---:|---:|
| 512 | 641 | 639 | 644 | **624** | 1.028× |
| 1,024 | 1,329 | **1,232** | 1,255 | 1,300 | 1.078× |
| 1,536 | 1,970 | **1,830** | 1,866 | 1,921 | 1.077× |
| 2,048 | 2,654 | **2,430** | 2,478 | 2,588 | 1.092× |

Run one capacity at a time with 512, 1024, 1536 or 2048 on an idle GPU.

```bash
python -m benchmarks.packed_h256 /tmp/panels.json 1b dual --panels 2048
```

A and B use ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four seconds
between groups. C and D have one observation each per group in alternating
order. Each observation is the median of three four-replay intervals per
phase. C and D are lighter screens. On all four shapes the compiled forward
result, input gradient, both weight gradients, route gradient and CUDA RNG
state matched exactly under synchronized draws. An independent [CLI repeat](routed_confirm.json)
at 2,048 slots measured 2,651 → 2,435 µs for A versus B (1.089×).

Full training was not bitwise identical. Step one had identical loss and
a 0.0004 difference in gradient norm near 91.30. The last 20 training losses
averaged 2.306 versus 2.345. This short timing pair cannot establish the
cause of that difference or a convergence effect. Both runs had finite
metrics and zero expert repairs.

## Earlier gate/up dX timing shift

The [earlier profile](README.md) showed an unexplained dX gain after the
attention change. At median attention work, both old and new traces took
about 523 µs for 16 GEMMs in the first backward layer. In the next layer
the first two GEMMs still took 41–50 µs, but the other 14 fell from about
38 to 18 µs each. P2 retained that pattern in both arms.

A separate dX graph including token reductions took 347 µs warm and
426 µs after a cache flush outside timing. Varying buffer offsets over
160 placements yielded roughly 427–465 µs cold. Neither test reproduced
the entire earlier difference. The historical cause remains open and
none of that change is counted toward this comparison.

[Compiled samples](routed_blocks.csv) · [Training steps](routed_steps.csv) ·
[Trace totals](routed_traces.csv) · [Schedule tests](../../tests/test_edu_expert_schedules.py)
