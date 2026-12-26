# Which E32 linears account for the loss gap?

**Switching QKV and O to NVFP4 increased held-out loss on all six runs. Switching only SiTU increased it on five of six.** Both groups contribute. Switching only SiTU gave a smaller mean loss penalty with AdamW. With Muon plus AdamW the two isolated switches had very similar mean penalties.

Each row compares against a full MXFP8 run with the same initialization, training bytes, mask, optimizer and validation data. All 12 new controls reproduced the original 1,500 training records and all five validation checkpoints exactly. The combined rows reuse the [earlier runs](../per_sample/README.md). The experiment keeps QK RMSNorm, BF16 bidirectional attention, FP32 rotary tables, RMSNorm before both branches and no sink. Sinkhorn runs independently on 512-token samples. All 8,192 tokens share QB and repair.

## Matched 1,500 updates

Loss differences are nats per hidden byte. Accuracy differences are percentage points. Each difference is the mean over seeds 741–743. Native scoring uses the training format. Common scoring runs the same trained weights in the MXFP8 model. Speed is the median paired complete-update speedup over the full MXFP8 control.

| Optimizer | NVFP4 in forward and backward | Speed | Native loss Δ | Native accuracy Δ | Common loss Δ | Common accuracy Δ |
|---|---|---:|---:|---:|---:|---:|
| AdamW | QKV + O | 1.056× | +0.01439 | −0.506 | +0.01274 | −0.416 |
| AdamW | Shared + routed SiTU | 1.065× | +0.00547 | −0.107 | +0.00518 | −0.068 |
| AdamW | Both | 1.123× | +0.01401 | −0.352 | +0.01095 | −0.296 |
| Muon + AdamW | QKV + O | 1.039× | +0.00770 | −0.365 | +0.00604 | −0.287 |
| Muon + AdamW | Shared + routed SiTU | 1.043× | +0.00786 | −0.433 | +0.00540 | −0.397 |
| Muon + AdamW | Both | 1.095× | +0.01093 | −0.521 | +0.00529 | −0.293 |

### Interpretation

- With AdamW, one seed drives much of the projection result. The three native loss increases were 0.00800, 0.03176 and 0.00342. On seed 742 the common MXFP8 evaluation still had a 0.02982 penalty. Rounding during validation explains little of that run's gap.
- The effects depend on the rest of the model. On AdamW seed 742, enabling both groups yielded +0.01668 despite the projection-only penalty of +0.03176. On seed 743, SiTU alone cost more than the projections alone. Assigning a fixed share of the combined gap to either family would overstate the evidence.
- With Muon, moving both groups to MXFP8 for evaluation recovered about half the combined loss penalty. The remaining common gap was similar for both hybrids and the all-NVFP4 run. Three seeds leave considerable uncertainty about small differences.
- The combined recipe delivered the most throughput. For AdamW at this shape, keeping QKV and O in MXFP8 is a useful quality control. No recipe in this matrix reached 1.30× full-update speed. These switches change forward and backward together and do not isolate the attention core, QKV versus O or optimizer sensitivity.

[Protocol and reproduction](protocol.md) · [Summaries and seed dispersion](summary.csv) · [Individual effects](interactions.csv) · [All checkpoint scores](curves.csv) · [Timing, memory and gradient statistics](updates.csv)
