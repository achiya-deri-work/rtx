# When to pack linear weights on an RTX 5090

[Inference API](../inference.md#choose-by-measured-inference-latency) · [Paired samples](prepacked.json) · [MoE profiles](moe_profile.json)

The [original scorecard](results.md) compared both dynamic execution and explicit weight conversion against BF16. Here the denominator for the speedup is the time of the selected path. The control is the **same low-precision layer running dynamic inference**. Neither side stores activations or prepares operands for backward. Both start from BF16 inputs and include activation quantization. Only the dynamic path quantizes the weight each call.

The calibrated path keeps the dynamic winner's native scale layout and rounding policy. NVFP4 also keeps the same row regions and reads the fixed weight factors and live input factors from separate buffers. This avoids concatenating scales in the hot path. In contrast, ordinary NVFP4 weight conversion changes regional scaling to a current tensor scale.

## Results

Each entry shows dynamic time divided by packed time. **Bold ratios** come from an independent comparison after selecting packed execution. Entries marked **dynamic** show the rejected packed candidate's calibration ratio in parentheses. The selected implementation in those cases still quantizes weights on each call.

| Projection | Tokens | Input → output | MXFP8 | NVFP4 |
|---|---:|---:|---:|---:|
| QKV | 1,024 | 1,024 → 3,072 | **1.112×** | **1.477×** |
| QKV | 2,048 | 1,024 → 3,072 | **1.079×** | **1.105×** |
| QKV | 4,096 | 1,024 → 3,072 | **1.079×** | **1.076×** |
| QKV | 8,192 | 1,024 → 3,072 | dynamic (1.047×) | **1.062×** |
| Output | 4,096 | 1,024 → 1,024 | dynamic (1.007×) | **1.253×** |
| Down | 8,192 | 4,096 → 1,536 | dynamic (1.049×) | **1.097×** |
| Wide | 16,384 | 2,048 → 2,048 | dynamic (1.031×) | dynamic (1.051×) |

Three of the original eight cases and all six additional QKV cases passed. The 16K NVFP4 average hides a group at 1.043×. Admission requires **every group** to reach 1.05× before rounding. The threshold applies to this calibration, with no guarantee under different operating conditions.

More tokens spread the same weight-quantization cost across more GEMM work. For example, a separate 20-replay MXFP8 profile of the wide case held the GEMM schedule fixed. Median quantization dropped from 58.3 to 50.9 µs, while both GEMMs took about 202 µs. A 5% speedup from that starting point needs about 12.4 µs of savings.

### Method

- Use the [scorecard environment and shapes](README.md), including the thorough policy on the dynamic source. The three shorter QKV inputs use prefixes of the 8K example. Each token count gets its own search.
- Search eligible GEMM traversal, tile depth and input quantizer schedules with a fixed weight payload. The search tried 9 MXFP8 or 13 NVFP4 candidates per case. Reject mismatches against the dynamic BF16 output. Calibrate with four interleaved groups of captured CUDA graph replays.
- Verify the selected module and dynamic module under fullgraph compilation on the example and a second input. All outputs matched exactly. Independently measure 12 replays per observation and 16 observations per arm, with the [same four orders and four-second gaps](README.md#measurement). Every accepted path repeated its win in all four groups. In the JSON, `selected.groups` contains dynamic / packed calibration ratios. The raw `groups` contain milliseconds per 12 replays of dynamic (A) and selected (B).
- These are warm, fixed-shape timings. Setup time, compilation and one-time packing are excluded. The 1K–4K QKV rows illustrate prompt-sized workloads. They do not measure single-token decoding.

## Where BalancedMoE loses time

The [original timings](results.md) include the shared expert, router, routed experts and combine. E32 has 512 assignments per expert with hidden width 128. E60 and E100 have 2,048 and 1,024 assignments respectively with width 256. The BF16 control uses compiled batched GEMMs, the same routing objective and ordinary autograd saves.

### E32 shared expert

The training tuner selected on-chip quantization for the shared MXFP8 down projection in both low-precision models. That kernel took about 87 µs in the trace. We transplanted only the separately tuned forward down projection, including its input quantizer and GEMM, into the training configuration. The replacement quantizes once before the GEMM. All other settings stayed fixed. The maximum relative L2 difference over output, input gradient and parameter gradients was zero on the test input.

| Routed forward | Forward, µs | Backward, µs | F+B, µs | F+B speedup |
|---|---:|---:|---:|---:|
| MXFP8 | 346 → 286 | 342 → 341 | 705 → 644 | 1.094× |
| NVFP4 | 354 → 295 | 258 → 257 | 627 → 562 | 1.116× |

These paired ratios compare two RTX schedules. The [subsequent full-layer study](moe_panels.md) tested complete down-projection proposals, saved expert outputs and grouped backward execution against compiled BF16.

### Larger experts

The following are median backward spans in milliseconds over six CUDA profiler replays. Each row splits at the first routed backward kernel and the end of its token reduction. The last column is a **subset** of routed time. It counts the four gradient matrix products, including their grouped launches. The derivative column in the raw data also captures recomputation work, which can include additional matrix multiplication.

| Shape | Routed forward | Total backward | Shared + casts | Routed | Router + add | Gradient GEMMs |
|---|---|---:|---:|---:|---:|---:|
| E60 | MXFP8 | 4.029 | 1.207 | 2.428 | 0.391 | 0.823 |
| E60 | NVFP4 | 2.881 | 1.203 | 1.274 | 0.404 | 0.563 |
| E100 | MXFP8 | 4.819 | 1.586 | 2.752 | 0.478 | 0.978 |
| E100 | NVFP4 | 3.547 | 1.595 | 1.463 | 0.491 | 0.624 |

Both routed backward paths use MXFP8. The NVFP4 forward path retains gate/up preactivations and routed outputs. Its specialized backward prepares panels of routed gradients and processes expert groups with ping-pong GEMMs. On these two shapes it recomputes the gated product. The MXFP8 forward path selected a different grouped implementation that recomputes the gate/up projection in backward.

On E60, the MXFP8 routed path alone used 425 µs for recomputation and the activation derivative, 371 µs for route gradients and 319 µs for packing routed output gradients. Together those three operations took more time than the four gradient GEMMs. Per-route gradient calculation belongs to the routed span, separate from the final router projection and residual addition. Shared and router timings barely changed between formats. The largest opportunity is bringing the panel schedule and saved-state choices to MXFP8 while accounting for their memory cost.

Profiler overhead is particularly visible on short E32 forwards. Use the independent CUDA event comparisons for speedups. Traces attribute time and do not establish DRAM saturation.

## Reproduction

After [warming the scorecard cache](README.md#reproduce), reuse its output directory on an idle RTX 5090.

```bash
python -m benchmarks.bench_prepared_linear --out "$out"
python -m benchmarks.bench_prepared_linear --out "$out" --cases qkv --tokens 1024 2048 4096
python -m benchmarks.profile_readme_moe --out "$out"
```

The profiler recognizes the grouped and panel schedules used here. A different winning kernel family may need new trace boundaries.
