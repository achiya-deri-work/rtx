# Packed MXFP8 attention backward on FineWeb-Edu

On RTX 5090 GPU 1 the attention block in the NVFP4 1B encoder took
**4.067 ms for backward**, down from **5.000 ms**. Both versions use
bidirectional MXFP8 attention, 16 heads of width 64 and 51,200 positions.
The block includes RMSNorm, QKV projection, QK normalization, RoPE,
attention, output projection, and gradients of the input and parameters.

## Compiled block

| Prepacked projections | Phase | Previous ms | New ms | Median speedup | Range over batches |
|---|---|---:|---:|---:|---:|
| NVFP4 | Forward | 1.580 | 1.469 | 1.076× | 1.063–1.087× |
| NVFP4 | Backward | 5.000 | 4.067 | 1.228× | 1.227–1.230× |
| NVFP4 | Combined | 6.582 | 5.538 | 1.188× | 1.184–1.190× |
| MXFP8 | Forward | 1.850 | 1.716 | 1.078× | 1.077–1.088× |
| MXFP8 | Backward | 6.456 | 5.614 | 1.151× | 1.149–1.152× |
| MXFP8 | Combined | 8.306 | 7.331 | 1.134× | 1.133–1.135× |

The comparison uses the same initialized weights and tuned projections in
both arms, synthetic BF16 inputs and upstream gradients, FP32 rotary
tables and four [real length profiles](../benchmarks/edu_attention_lengths.json).
These profiles cover the low end, two interior samples and the high end of
attention work among the first 128 shuffled batches. They were held out
of the schedule screen. Forward outputs matched bit for bit, with the
CUDA RNG reset before comparing gradients. The maximum relative L2
difference over individual gradient tensors was 0.0306% with NVFP4
projections and 0.0200% with MXFP8. The reference is the previous
MXFP8 implementation. FP32 dQ atomics and parameter reductions can
accumulate in a different order.

Each group uses one profile and four samples per arm, alternating
ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four seconds between groups.
A sample is the median of 12 forward and backward CUDA graph replays.
The table reports medians of group times and medians of paired group
ratios. Timings exclude compilation, optimizer updates and changing the
inputs between groups. Raw samples are available for [NVFP4](edu_attention_nvfp4.json)
and [MXFP8](edu_attention_mxfp8.json).

```bash
python -m benchmarks.benchmark_edu_attention build/edu-attention --precision nvfp4
python -m benchmarks.benchmark_edu_attention build/edu-attention --precision mxfp8
```

A [clean repeat](edu_attention_clean.json) using kernel commit
`0df4340` and fresh projection tuning caches measured **1.223× backward**
and 1.184× combined with NVFP4 projections. MXFP8 projections measured
**1.147× backward** and 1.131× combined. Both repeats used the same
profiles and passed the same output and gradient checks.

## Where the time went

* The training packer already splits each document at 1,024 tokens.
  Launching for 4,608 wasted work on empty tiles. The tighter bound
  preserves document boundaries and the tokens in each batch.
* One warp stages three FP32 statistics for the eight warps working
  on a tile. Four-byte asynchronous copies accommodate odd token offsets.
  Each lane caches one 32-token panel of Q and dO scale bytes. The
  warp shares these with shuffles. Longer inputs use the prior loader.
* The dO packer and inverse RoPE kernel traverse heads first. The latter
  reduces 16 rows per partial gradient. The backward implementation
  writes the three gradients directly into projection order, removing a
  full concatenation before projection backward.

In a component screen on one additional batch, the existing direct QKV
writer took 2.653 ms for attention backward with the old schedule and
2.205 ms with the new one. The central attention kernel fell from
1.720 to 1.394 ms. Separately, on an NVFP4 block screen, the old layout
took 5.049 ms, the tighter bound alone took 4.989 ms, adding the new
schedule took 4.616 ms and direct gradient writes brought it to 4.115 ms.
These single-batch breakdowns explain the improvement. The table above
uses independent trials.

The original Edu study used `packed_qkv_v1` and schedule
`(2, 9, 4, 41, 6)`. The benchmark now uses the native plan for fresh runs.
The [paired-row follow-up](edu_attention_profile/paired_rows/README.md)
compares plan 41 with plan 43 using `--paired-rows`. The native opening
targets 100 slots with a 1,024-token bound and 16 equal Q and KV heads
of width 64. The full training run below used the local Edu trainer and
its linear router. The [block benchmark](../benchmarks/benchmark_edu_attention.py)
runs without the trainer or corpus.
Other eligible bidirectional MHA64 shapes can try the two tile orders
through tuning. Causal, GQA, cross-attention and longer sequences have
separate scheduling rules.

## Matched 1B training

Two sequential 96-update runs on the same GPU used 12 layers, 51,200
positions per update, NVFP4 projections and experts, MXFP8 attention
and full Muon. Both loaded the same initial state, shuffled inputs and
masks. All 96 batch hashes matched. The first attempt selected different
expert and Muon schedules. The comparison below reran the control with
the candidate's cache and verified byte-identical optimizer, storage
and training plan records. The SHA256 of each plan file was
`02e38f20fc8ffed6c2ebf446ea6aad0e13c6dcd80c1f085a6881506e5a4f3eb5`.

| Mean over updates 17–96 | Previous | New |
|---|---:|---:|
| Model forward and backward including table refresh | 171.76 ms | 155.92 ms |
| Optimizer | 39.94 ms | 39.98 ms |
| Wall time per update | 212.48 ms | 196.67 ms |
| Positions per second | 240,962 | **260,331** |
| Peak allocated across setup and training | 17.39 GiB | 17.39 GiB |

The **8.04% throughput gain** includes CPU batch preparation, backward,
optimizer and scalar reads. It excludes compilation, validation, saves
and the first 16 updates. Ratios for consecutive 20-update windows were
1.077×, 1.077×, 1.082× and 1.085×. The two runs were sequential, so
the four windows are correlated. See the [step measurements](edu_attention_steps.csv).

Both runs started at 5.614 validation loss on document boundaries. All
losses and gradient norms were finite. During updates 77–96, training
loss averaged 2.305 versus 2.331 and masked accuracy averaged 34.66%
versus 34.26%. The new run trailed slightly in this window. This short
performance test did not evaluate final held-out quality or convergence
across seeds.
