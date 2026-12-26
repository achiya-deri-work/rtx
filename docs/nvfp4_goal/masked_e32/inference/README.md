# Trained bidirectional E32 inference

The NVFP4 snapshot was faster than the packed MXFP8 snapshot in every measured group on both 5090s. The largest improvement at 128 tokens came from changing how the router enforces quotas. It also helps the MXFP8 and BF16 controls.

## Complete model speed

Six D512 bidirectional layers, fixed QK RMSNorm, no sink, BF16 attention, top four of 32 routed H128 experts and one shared H512 expert. Both low-precision paths pack QKV, O and both SiTU branches. Each row uses one trained NVFP4 checkpoint for all three inference formats. AdamW ran on GPU 0, Muon with AdamW on GPU 1. The two rows per shape differ in both board and learned parameters.

| Checkpoint | Batch × length | NVFP4 vs MXFP8 | NVFP4 vs BF16 | Loss change vs MXFP8 | Accuracy change, pp |
|---|---:|---:|---:|---:|---:|
| AdamW | 1 × 128 | 1.091× | 1.045× | +0.00477 | +0.123 |
| Muon | 1 × 128 | 1.041× | 1.016× | +0.00658 | −0.225 |
| AdamW | 1 × 512 | 1.073× | 1.083× | +0.00385 | −0.127 |
| Muon | 1 × 512 | 1.060× | 1.089× | +0.00654 | −0.223 |
| AdamW | 8 × 512 | 1.142× | 1.332× | +0.00353 | −0.061 |
| Muon | 8 × 512 | 1.133× | 1.317× | +0.00582 | −0.203 |
| AdamW | 16 × 512 | 1.141× | 1.454× | +0.00348 | −0.051 |
| Muon | 16 × 512 | 1.119× | 1.424× | +0.00672 | −0.178 |

The 128-token rows use the [segmented comparison](quota.csv) for every precision. Longer inputs already used segmented quotas in the [original pass](paired.csv). The ratios compare changing-input CUDA graph replay to logits after fullgraph compilation, with 16 observations per arm. The CSVs include p50, p95, p99 and the range of four group ratios. Timing excludes compilation and search. Validation covers 4,892 masked targets in the short prefixes and 19,712 in the full sequences. Loss increased for NVFP4 on every comparison with MXFP8. This is a readout comparison on the same weights. It does not measure training speed or fixed-time learning.

## Short-input routing

At 128 tokens and four experts per token, direct quota ranking can scan all 512 proposals per active proposal. Segmenting proposals by expert and using the cached radix selector reduced full-model latency. This changes the repair implementation only. Both use per-sample soft normalization and pool-wide hard balancing.

| Checkpoint | NVFP4 median, direct → segmented | NVFP4 speedup | MXFP8 speedup | BF16 speedup |
|---|---:|---:|---:|---:|
| AdamW | 2.046 → 1.080 ms | 1.893× | 1.862× | 1.871× |
| Muon | 2.134 → 1.101 ms | 1.941× | 1.871× | 1.895× |

All logits were identical across the two algorithms for all 256 validation prefixes, before and after timing, in each precision. A separate opt-in [quota search](../../../../benchmarks/tune_masked_quota.py) timed both candidates with the first layer's BF16-path affinities on four masked examples. It chose segmented on both GPUs and recovered the same selection from disk with no additional trials. Cold selection took about six seconds and reload took about 0.4 s per board. The shared inference timing above uses the two explicit schedules, independently of the tuning decision. The public router default is unchanged.

## Snapshot size and setup

Model storage including buffers was **27.57 MiB NVFP4**, **49.37 MiB MXFP8** and **94.41 MiB BF16**. The packed NVFP4 model occupies 44.2% less space than packed MXFP8. This excludes workspace, activations and CUDA graph pools. The first eager call on each of four shapes took a cumulative 59–69 s for NVFP4 and 199–201 s for MXFP8 with an empty cache. With saved choices a new process took 12–19 s and 11 s respectively. Setup and search portfolios differ between formats.

Both original training trajectories reproduced exactly through step 1,500. Fresh-process validation checked the same checkpoint hash, tuning journals, MXFP8 winners, expert plans and eager output hashes. Graph replay reproduced compiled logits exactly across 16 distinct input batches per shape, before and after timing. Eager and compiled logits can differ. Their relative L2 difference on the first batch reached 3.54% in the low-precision arms. The comparison uses compiled quality throughout.

[Protocol and reproduction](protocol.md) · [AdamW cold](maskedqual0.cold.json) · [AdamW restart](maskedqual0.timed.json) · [Muon cold](maskedqual1.cold.json) · [Muon restart](maskedqual1.timed.json) · [AdamW repair](shortquota0.json) · [Muon repair](shortquota1.json)
