# Packed Edu 1B attention gradient preparation

Fusing the inverse MXFP8 prologue with both NVFP4 QKV gradient fits saved
**1.73 ms per update** in the profile. The matched 1B training pair saved
**1.28 ms wall time per step**. Both use the [faster router](repair.md).

| Mean over updates 17–96 | Joined BF16 | Fused |
|---|---:|---:|
| Model incl. table refresh | 151.13 ms | 149.80 ms |
| Optimizer | 39.91 ms | 39.94 ms |
| GPU step | 191.04 ms | 189.74 ms |
| Wall time | 191.81 ms | 190.54 ms |
| Positions/s | 266,927 | 268,715 |
| Peak allocated | 17.39 GiB | 17.38 GiB |
| Peak reserved | 23.43 GiB | 22.67 GiB |

Throughput rose **0.67%**. Four consecutive 20-update windows gained
0.47%, 0.76%, 0.82% and 0.63%. The sequential runs used the same RTX
5090 GPU 1, PyTorch 2.15.0+cu132, local Edu harness at base `fb0cd34`,
initial weights, 96 batch hashes, training RNG seed, 100 slots, 51,200
tokens, maximum length 1,024, 16 heads of width 64, attention schedule
`(2,9,4,41,6)`, selected projection and optimizer plans. Fused ran first.
As in the [initial study](README.md), timing excludes validation, compilation,
profiling and checkpointing. Allocator reservations can change between
processes. Peak live allocation changed by less than 1 MiB.

## Trace attribution

Three additional batches span p10, p50 and p90 of attention work. All
times below sum 12 layers, averaged across those three GPU traces. The
random draw moved earlier in the fused arm and is charged in both.

| Work | Joined BF16 ms | Fused ms |
|---|---:|---:|
| Inverse RoPE, QK norm and both operand fits including V | 9.552 | 7.747 |
| Global peaks and stochastic scale rounding | 1.298 | 1.348 |
| Random draws | 0.477 | 0.471 |
| QK parameter reductions | 0.264 | 0.292 |
| **Preparation** | **11.592** | **9.859** |
| All attention including projections and prenorm | 65.703 | 64.158 |

The attention core and projection GEMMs are unchanged. Some of the
measured savings were offset by dO packing and the QKV gradient GEMMs.
The time reduction in preparation was 14.95% (1.176× speedup).

## Boundary and qualification

The [kernel](../../rtx/kernels/mx_inverse_axes.py) reconstructs Q and K
from the saved MXFP8 payloads and FP32 reciprocal RMS values. Each warp
handles 16 consecutive tokens of one head. It preserves the existing
FP32 reduction order, rounds the two gradients to BF16 in registers and
stages them in shared memory. Separate warp groups encode 16 channels for
dX and 16 tokens for dW. V retains its independent packer. All three use
one pair of global maxima and the original stochastic rounding draws.

This avoids writing and rereading 200 MiB of reconstructed BF16 Q and K
per layer. The 400 MiB figure is logical traffic, not measured DRAM
traffic. dQ accumulation, dK and dV still use global memory. No forward
work was added.

The exact variant was screened at 128, 256 and 512 threads, with loop
unroll 1, 2 and 4. The selected 256-thread, unroll-4 tile took about
675 µs for inverse, operand fits, maxima and partial summation in isolation.
A 627 µs variant reordered the FP32 parameter sum. It was left out to
preserve the reduction contract. The small schedule gap among adjacent
256-thread variants did not justify another startup search. The regular
prenorm packing and projection tuners still choose their schedules.

The [optimizer bridge](../../rtx/optim/_packed_qkv.py) is limited to the
measured packed, bidirectional, direct NVFP4 QKV training shape. Other
layouts, frozen projection paths, MXFP8 weights and inference keep the
ordinary path. New NVFP4 Edu runs record `packed_qkv_axes_v2`. Resuming
a v1 checkpoint preserves the joined path.

Identical upstream dQ, dK and dV gave byte-identical payloads, rounded
scale tensors, outer factors and QK parameter gradients against the
unfused implementation. Tests include sparse and all-zero gradients.
The complete attention backward includes floating-point atomic reductions.
Independent training trajectories differed. Mean loss over the final 20
updates was 2.32989 and 2.32969 respectively. This is a timing check,
not evidence of convergence parity.

## Reproduce the compiled block comparison

Run from the repository with the SM120 environment active. The four
length profiles are included and require no training corpus.

```bash
python -m benchmarks.benchmark_edu_attention build/edu-axes --inverse
```

Each group uses a fresh length profile, input and upstream gradient.
The groups use ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four seconds
between groups. Forward and backward are separate compiled CUDA graphs.
The two arms start the comparison with matched RNG state.

| CLI repeat | Joined backward ms | Fused backward ms | Backward speedup | F+B speedup |
|---|---:|---:|---:|---:|
| 1 | 4.074 | 3.938 | 1.034× | 1.025× |
| 2 | 4.090 | 3.959 | 1.033× | 1.024× |
| 3 | 4.103 | 3.982 | 1.030× | 1.024× |
| 4 | 4.154 | 4.014 | 1.035× | 1.026× |

Forward outputs were identical across both comparisons. Maximum relative
gradient L2 across all eight profile comparisons was 0.000106 or less.

[Block measurements](inverse_block.json) · [CLI repeat](inverse_confirmed.json) ·
[Training steps](inverse_steps.csv) · [Trace totals](inverse_traces.csv) ·
[Operand tests](../../tests/test_mx_inverse_axes.py)
