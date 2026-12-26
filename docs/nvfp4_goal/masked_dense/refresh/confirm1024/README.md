# D1024 Muon full-update qualification

**1.26791× MXFP8 across three seed medians.** All 12 interleaved groups passed the revised 1.25× target. This result qualifies complete training throughput on the eight-block D1024 H2560 bidirectional encoder at 16 × 512 tokens on HOME RTX 5090 GPU 1.

| Seed | MXFP8 ms | NVFP4 ms | Paired speed | Weakest group |
|---|---:|---:|---:|---:|
| [741](muon741.json) | 32.106 | 25.305 | 1.27009× | 1.26943× |
| [742](muon742.json) | 32.186 | 25.368 | 1.26791× | 1.26566× |
| [743](muon743.json) | 32.177 | 25.377 | 1.26739× | 1.26490× |

The [plan](plans.json) uses grouped Muon execution for both precisions with the same optimizer recipe as the original archive. Both paths use BF16 attention, RMS-normalized Q and K, and FP32 RoPE. NVFP4 uses the [paired gate stores](../situ_panels/README.md), one-grid packing and inline stochastic scale generation. Weight-gradient reduction order is unchanged. No split-K candidate participates in this result.

Each precision reproduced its own archived initial scores, 1,500 losses, accuracies and gradient norms per seed, and all validation readings including the common evaluator. The [fixed-token gap](../../../masked_penalty.md) remains. This is a schedule check on archived data. The speedup comes from the whole stack and cannot be attributed to the paired stores alone.

The [scorecard](../../../bidi_targets.csv) uses 16 wall-time windows of 93 updates per arm after 12 warmup updates. Each group compares four windows per arm, with four seconds between groups. Training includes optimizer and metric readback. It excludes setup and validation. Phase timings sample the final step of each window. Incremental setup allocation peaks were 3.05–3.29 GiB for MXFP8 and 2.96 GiB for NVFP4. The arms share a process, so allocation order matters.

Use the [HOME environment](../../../masked_e128/protocol.md) with the repository on PYTHONPATH. Run from the project root with a fresh output folder.

```bash
CUDA_VISIBLE_DEVICES=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 python -P -m benchmarks.confirm_dense_pack /tmp/wide-pairs --muon-width 1024
python -P -m benchmarks.report_bidi_targets /tmp/bidi_targets.csv
```

The second command rebuilds the table from the archived files in the repository.
