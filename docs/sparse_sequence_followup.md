# 303M Sequence residual damping and attention backward

[Matched scores, timing samples and checks](sparse_sequence_followup.json) · [Earlier profile](sparse_sequence_postsave.md)

## Residual experiment

The 4× Sequence model applies `branch / sqrt(1 + k² mean(branch²))` before **each** attention and expert addition. Each token uses its own FP32 mean across 768 channels. The skip stays unchanged. A single k applies to all 16 branches. The resulting branch RMS approaches 1/k for large inputs.

All four runs used seed 842, 3,000 updates of 60 × 512 tokens, 92.16M tokens and peak LR 0.00035 on GPU 1. Initialization, training offsets, mask streams at every checkpoint, validation inputs and optimizer schedules matched. Each 512-token sample has independent Sinkhorn normalization. QB and repair balance groups of 15. Experts use SwiGLU with NVFP4 forward, MXFP8 backward and full five-step Nesterov Muon. The remaining weights use AdamW. Attention and QKV use MXFP8. The runs used the original attention schedule and separate QKV packing throughout.

| k | Final validation loss | Held-out loss | Held-out accuracy | Correct vs k=0 | Steady kTok/s | Wall kTok/s |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.55581 | 0.40282 | 87.976% | — | 521.0 | 503.7 |
| ½ | 0.56317 | 0.40549 | 87.880% | −31 | 504.9 | 482.2 |
| 1 | 0.56119 | 0.40604 | 87.920% | −18 | 506.9 | 490.0 |
| 2 | 0.55907 | 0.40503 | 87.939% | −12 | 505.8 | 489.5 |

The new k=0 control materializes the same BF16 attention branch as the other arms. Omitting `--residual-k` retains the original fused addition, which scored 0.40719 on the earlier run. That comparison alone would reverse the ranking. The 32 validation windows and the 420 separate held-out documents use different sampling policies. Wall throughput includes validation and checkpoint publication, excluding startup and final archival.

Of 28 held-out groups of 15 documents, k=½, 1 and 2 improved loss in 12, 9 and 11 groups. The paired 95% bootstrap intervals for the loss differences all include zero. The calculation resamples 28 groups with replacement 20,000 times, dividing the summed loss difference by the number of masked targets in each draw. This describes sensitivity to document selection on one seed. Each model had zero logged NVFP4 range violations.

| k | Mean attention shrinkage | Attention p95 | Mean expert shrinkage | Expert p95 |
|---|---:|---:|---:|---:|
| ½ | 1.27% | 2.19% | 2.31% | 7.81% |
| 1 | 3.57% | 7.97% | 5.76% | 22.58% |
| 2 | 9.40% | 22.59% | 12.90% | 42.12% |

Shrinkage is one minus the multiplicative factor, pooled over all tokens and all eight layers per branch type on the held-out set. Replaying each damped model with the measurement enabled reproduced its held-out score.

## GPU 0 performance experiments

| Timed region | 2× before → after, ms | 4× before → after, ms | Change |
|---|---:|---:|---|
| Expert backward | 0.769 → 0.783 | 1.546 → 1.540 | Route gradient and dY packing fusion |
| Attention layer forward + backward | 1.196 → 1.158 | 2.465 → 2.334 | Inverse RoPE and QKV gradient packing |
| Attention backward core | 0.228 → 0.219 | 0.444 → 0.421 | Schedule heads across three sequences |
| Complete GPU update | 35.086 → 34.764 | 59.182 → 57.797 | QKV fusion plus three-sequence schedule |

- The expert prototype reproduced all four gradient tensors exactly. The full backward measurements did not justify changing dispatch.
- The opt-in `--inverse-pack` path preserves BF16 rounding at the inverse boundary and packs the two gradient orientations for dX and dW directly. A separate kernel transposes and packs X and weights. All eight operand and scale buffers matched byte for byte at both sizes. This path requires the study's fixed Q/K affine and gain, vector QKV and dual-stream backward.
- The 128-register cap slowed the 4× screening case from 460 to 745 µs. The selected schedule changes CTA order without reducing accumulation precision. The default change targets bidirectional 12-head MHA64 with a 512 bound and batches of 30 or 60. The tuner retains the old order. A nonmultiple of three falls back to heads first.
- The combined 4× speedup was 1.024×. The 2× result of 1.009× falls inside the 2% tolerance. Isolated timings showed more variation. The 4× Nsight Systems trace attributed 3.47 ms to the attention backward core, 2.10 ms to inverse and gradient packing and 0.34 ms to weight and input packing across eight layers.

Each timing comparison used ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps. The table shows pooled medians. Speedups use within-block ratios. Complete samples reset optimizer state and replay six updates with LR 0.000035, using the final 2× seed 841 or 4× seed 842 checkpoint. All twelve individual reset checks matched assignments, repair rounds, loss and hits. Maximum relative gradient-norm change was 0.013%. Master-weight differences were similar to repeated baseline runs with FP32 atomic accumulation. These performance checks do not establish long-run convergence of the fused path.

## Recomputing the SwiGLU product in expert backward

[Paired samples, reset checks and replay memory](sparse_sequence_recompute.json)

The H256 NVFP4 SwiGLU trainer and sequence profiler accept `--swiglu-pack recompute`.
Forward still rounds the product to BF16 for the NVFP4 down projection. Backward
already reads gate and up for the two derivatives. It uses those values to rebuild
the product in registers and pack the token-axis MXFP8 operand for the down weight
gradient. The route gradient still uses the original projected expert output.
This saves one BF16 product per routed slot across the forward/backward boundary.
The default remains `separate`.

| Comparison | Sequence | GPU update, ms | kTok/s | Paired speedup |
|---|---|---:|---:|---:|
| Product only | 2× | 33.454 → 33.320 | 459.1 → 461.0 | 1.0048× |
| Product only | 4× | 57.805 → 57.342 | 531.4 → 535.7 | 1.0082× |
| Combined | 2× | 33.985 → 33.328 | 452.0 → 460.9 | 1.0198× |
| Combined | 4× | 58.949 → 57.550 | 521.1 → 533.8 | 1.0247× |

Product-only pairs use inverse packing and attention backward schedule 32 in
both arms. Combined pairs start from separate QKV packing, schedule 31 and
the saved product. B always uses `--inverse-pack --swiglu-pack recompute` with
schedule 32. These are independent comparisons. Only the combined 4× result
cleared the 2% threshold. A synthetic 4× single-layer derivative and pack
screen measured 264.72 → 227.89 µs. The full update includes the optimizer
and excludes validation, checkpoints and initial compilation.

The pairs follow the six-update protocol above on PyTorch 2.15.0+cu132, with
2× on RTX 5090 GPU 1 and 4× on GPU 0. Each of 24 reset checks compared A, A
and B. Assignments, repair counts, loss and hits matched. Maximum relative
gradient-norm change between first A and B was below 0.012%. The MXFP8 data
and scale buffers for the three derivative outputs matched byte for byte on
the tested inputs. The extra FP32 division matters near BF16 rounding
boundaries. Multiplying by the derivative's cached sigmoid produced rare
differences against compiled SiLU. Long-run convergence remains untested.

| Product-only comparison | Saved products removed | Peak allocated, MiB | Peak reserved, MiB |
|---|---:|---:|---:|
| 2× | 240 MiB | 3795.9 → 3796.8 | 7642 → 7376 |
| 4× | 480 MiB | 3932.2 → 3931.2 | 11070 → 10604 |

Saved bytes are eight layers × 60 experts × 1024 or 2048 slots × 256 channels
× two bytes. The allocator values come from fresh processes running
`python -m benchmarks.profile_sparse_sequence CHECKPOINT_DIR CORPUS OUTPUT clean --inverse-pack --swiglu-pack POLICY`
for each policy. Peak statistics reset after graph capture and warmup.
Reserved memory includes cached blocks. The change in peak allocated memory
during replay was within 1 MiB at both sizes. A full training run could have
a different peak. Local timing drivers and raw logs are in
`autotune_logs/seq-next-1221/`.

## Reproduction

The local study directory is `autotune_logs/seq-res-1221/`. It includes the frozen training source, `study.py`, `probe.py`, `results.py`, the expert prototype, timing drivers and the trace. The separate 15,000-step experiment uses `long/residual_queue.py` and the same frozen source for k=0, ½, 1 and 2 at seeds 841–843. It starts fresh so the warmup and decay span the full budget. Each run consumes 460.8M tokens. Its results are excluded from the table above.
