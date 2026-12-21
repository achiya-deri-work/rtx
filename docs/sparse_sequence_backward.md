# Backward schedules for the 303M Sequence encoder

The 4× run reached **554.39k steady tokens/s** on an RTX 5090. Attention
backward and expert preparation each saved about 0.27 ms per update.
Inverse RoPE and QKV packing saved 0.016 ms.

[Measurements and learning curves](sparse_sequence_backward.json) · [Previous recipe and launch command](sparse_sequence_ordered.md#reproduction)

## Matched 4× training

| Metric | Previous | New |
|---|---:|---:|
| Steady tokens/s | 548,141 | 554,392 |
| Training tokens/s | 548,147 | 554,186 |
| Tokens/s including validation and saves | 519,714 | 527,505 |
| Peak allocated GiB | 5.260 | 5.260 |
| Final validation loss | 0.55948 | 0.55483 |
| Final validation accuracy | 83.338% | 83.471% |
| Held-out loss | 0.40283 | 0.39973 |
| Held-out accuracy | 88.034% | 88.232% |

Both runs used GPU 1, Torch 2.15.0+cu132, seed 842, peak LR 0.00035,
NVFP4 expert forward, MXFP8 backward and the same full Muon schedules.
They started from identical weights and consumed the same 92.16M tokens
over 3,000 updates. Validation and asynchronous checkpoints ran every
500 updates. Steady throughput is the median of 50-update intervals after
startup, excluding the first interval after each save. The last ten
intervals ranged from 550.49k to 552.93k tokens/s.

The common evaluation path scored 32,351 held-out targets. The new run
got 64 more correct. One seed does not establish a quality improvement.
The 2× comparison below covers replay only.

## Training graph

GPU time in ms per update. Each kernel row sums all eight layers and
averages 12 updates per arm in two six-update traces. The full update
uses separate, unprofiled timings and includes the optimizer.

| Work | 2× previous | 2× new | 4× previous | 4× new |
|---|---:|---:|---:|---:|
| Attention backward | 1.673 | 1.553 | 3.398 | 3.125 |
| Expert dY and X | 1.201 | 1.178 | 2.754 | 2.480 |
| Inverse RoPE and QKV packing | 1.022 | 1.008 | 2.076 | 2.060 |
| **Full update** | **33.094** | **32.912** | **56.496** | **55.932** |

The previous arm uses the schedules from `3ac3756`. Both arms replay
the same six batches from the same control checkpoint at LR 0.000035,
resetting weights, optimizer state and scales before each sample. We used
GPU 1 for 2× and GPU 0 for 4×. Each comparison ran ABBABAAB, BAABABBA,
BAABABBA and ABBABAAB with four-second gaps. The table reports medians
divided by six. The paired speedups use the within-block ratios.

All four blocks favored the new path at each size. The paired speedups
were 1.0061× at 2× and 1.0102× at 4×. Both fall inside the harness's
2% tolerance. The 2× expert kernel is identical in both arms, so its
timing difference cannot be attributed to a new expert schedule.

All 12 single-update reset checks matched routing assignments, repair
rounds, loss and hit count. The expert and QKV packers matched the prior
payloads and scales byte for byte. In isolated attention checks dK and
dV matched exactly. FP32 dQ atomics can land in a different order.
The largest observed relative L2 difference was 1.26e-8.

## Schedule selection

* **Attention backward.** Plan 33 copies the softmax maximum, inverse
  denominator and row correction into shared memory alongside Q and dO.
  Eight warps reuse the data. It retains the transposed K fragment and
  reduces four independent dS maxima before the warp reduction. It requires
  full 512-token bidirectional self-attention, 30 or 60 sequences, 12 heads
  of width 64, mode 0 and 16-byte-aligned statistics. Unsupported calls
  fall back to the previous loader. Plans 31 and 32 remain available.
* **Expert dY and X.** At 4×, process 256 slots across all 60 experts
  before advancing. Each CTA handles one 32-row group. At 2× the same
  schedule looked faster in isolation but took 1.214 ms versus 1.184 ms
  with real routing. The previous two-group schedule stays at 2×.
* **Inverse RoPE.** The fixed-shape study schedules 16 consecutive
  32-token groups per head and interleaves Q, K and V work. It unrolls
  four rows per warp. The BF16 rounding point and both MXFP8 scale
  layouts are unchanged.

Use the linked training command on the current code for the new path.
The schedule changes require no new flags. For 2× replay use 15,360
tokens per update and seed 841. The JSON includes isolated screens for
context, including timing variation flags. The training graph determined
which schedules to retain.
