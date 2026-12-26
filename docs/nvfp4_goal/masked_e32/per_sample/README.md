# Per-sample Sinkhorn for bidirectional E32

Per-sample Sinkhorn lowered final NVFP4 validation loss in all six matched comparisons. One improvement was only 0.00004. MXFP8 results varied by seed, with lower loss in three of six comparisons. With three seeds per optimizer, these results support using this policy for further bidirectional experiments. They leave the precision gap open.

Each 512-token sample has independent FP32 Sinkhorn reductions. The 16 samples share one 8,192-token pool for QB and exact repair. Each token gets four distinct experts. Each expert has 64 units of soft mass per sample and exactly 1,024 hard assignments across the batch. Hard counts can vary by sample, so other samples can still affect which experts a token receives.

## Final validation after 1,500 updates

The table compares the [archived batch-wide runs](../README.md) with the sample policy. Loss and accuracy are means across seeds 741–743 on the same 19,712 hidden TinyStories bytes. Speed is the median sample-to-batch throughput ratio. The two policies ran in separate sessions, so differences around 1% are inconclusive.

| Optimizer | Precision | Loss, batch → sample | Accuracy, batch → sample | Seeds with lower loss | Speed |
|---|---|---:|---:|---:|---:|
| AdamW | MXFP8 | 0.53549 → 0.53253 | 83.95% → 84.04% | 2/3 | 1.003× |
| AdamW | NVFP4 | 0.55345 → 0.54654 | 83.51% → 83.68% | 3/3 | 1.007× |
| Muon + AdamW | MXFP8 | 0.49857 → 0.49753 | 84.97% → 85.26% | 1/3 | 1.009× |
| Muon + AdamW | NVFP4 | 0.51211 → 0.50845 | 84.69% → 84.74% | 3/3 | 1.011× |

The within-session comparison alternated NVFP4 and MXFP8 updates. With per-sample Sinkhorn, NVFP4 reached **1.123×** MXFP8 throughput with AdamW and **1.095×** with Muon plus AdamW. Final NVFP4 loss exceeded MXFP8 by 0.01401 and 0.01093, respectively. Reading both models in MXFP8 reduced those gaps to 0.01095 and 0.00529.

The comparison checks the initialization, token and mask hashes, optimizer, device, measurement order and kernel schedules against each archived run. Both precisions use the same routing scope in training and evaluation. The E32 masked-byte harness defaults to this policy. Use `--sinkhorn-scope batch` to replay the older policy. Public router defaults and ragged routing are unchanged.

[Protocol](protocol.md) · [Scope comparison](scope_summary.csv) · [Seed-level results](scope.csv) · [Precision comparison](summary.csv) · [Timing](updates.csv) · [Checkpoint metrics](scores.csv)
