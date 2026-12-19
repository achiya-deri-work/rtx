# CuTe DSL 4.9 migration checks

The [SM120 feature trials](cute49/README.md) compare new kernel schedules
on the same compiler. The measurements below isolate the compiler migration.

The first RTX 5090 comparison supports keeping the extension compiler as
the default. Both workloads stayed inside the 2% latency tolerance. The
direction changed between groups, so the small differences do not establish
a speedup. See [installation](installation.md#requirements) for the compiler
switch and [raw measurements](cute_dsl_49.json) for the samples.

## Packed block timings

| Workload | 4.7 default | 4.9 extension | 4.9 legacy | Paired change, extension | Paired change, legacy |
|---|---:|---:|---:|---:|---:|
| ViT, 16 mixed image grids, 16,384 tokens, bidirectional MHA 24×64 | 12.284 ms | 12.293 ms | 12.281 ms | +0.028% | −0.013% |
| LM, 4×2,048 tokens, causal GQA 12:3×128 | 5.188 ms | 5.199 ms | 5.194 ms | +0.226% | +0.160% |

On Torch 2.14.1+cu132 each process ran one synthetic width-1536 block
with fixed schedules, BF16 inputs, MXFP8 attention and SwiGLU recomputation.
The measured step included the compiled forward and gradients for the input
and all parameters. It excluded setup, optimizer and data loading. Inductor
used full graphs, static shapes and disabled CUDA graphs. This comparison
preceded the final namespace and empty auxiliary argument changes.

Each workload used four groups in the order `ABBABAAB`, `BAABABBA`,
`BAABABBA`, `ABBABAAB`, with four seconds between groups. A ran 4.7.
Each B slot ran both 4.9 compilers, alternating extension-first and
legacy-first by group. Each arm had 16 samples of eight CUDA-event-timed
steps after two warmups per sample. Times are medians across samples.
Paired changes use the median of the four within-group median ratios to A.
Positive changes mean higher latency.

Inputs, parameters, upstream gradients and packing metadata matched by
hash. Forward outputs matched exactly. The largest per-tensor gradient
relative L2 differences against 4.7 were 0.0143% for the extension compiler
and 0.0434% for legacy. The raw `err` vectors list output, input gradient
and parameter gradients in that order. These are single-step comparisons.
Training convergence and retuned performance remain unmeasured.

## Compatibility checks

The Torch 2.14.1 and 2.15.0 CUDA 13.2 environments use Python 3.13.
The GPU checks cover attention forward and backward, full-graph compilation,
graph replay, MXFP8, NVFP4, routing, MoE and RMSNorm. The wider 2.14.1
attention and kernel suites used the existing Torch installation with
isolated 4.9 packages. The suites overlap.

| RTX 5090 run | Passed | Skipped |
|---|---:|---:|
| Torch 2.14.1, clean environment | 85 | 1 |
| Torch 2.15.0, clean environment | 85 | 1 |
| Torch 2.14.1, broader attention suite | 307 | 1 |
| Torch 2.14.1, MoE, routing, quantization and MLP | 308 | 2 |
| Torch 2.15.0, MS-EDEN and NVFP4 graph replay | 206 | 0 |

Both clean environments passed dependency and runtime validation with the
built wheel. The GPU tests ran against the working tree. The two skips in
the MoE suite cover a routing case outside the H128 path and the quarantined
epilogue. The other suites skipped the 36-SM scheduler. Two MS-EDEN tests
originally passed the occupancy hint twice on both DSL versions. They passed
on both after correcting the test helper.

On Torch 2.15, three fresh processes shared one empty MXFP8 object directory.
The extension, legacy and extension runs invoked `cute.compile` once, once
and zero times respectively for the same K pack. All packed bytes matched.

This check covers SM120 on RTX 5090. The 36-SM laptop scheduler, SM121
and the quarantined NVFP4 regional epilogue remain outside its scope.
