# E128 at greater depth and larger batch

[Controls and reproduction](protocol.md) · [Full step distributions](summary.csv) · [Routing stages](columns.csv) · [32K model](../../learning/README.md)

Increasing the batch from 32K to 64K exposed a routing fallback that cost about 33 ms per step in both formats. Restoring wide assignment and striped Sinkhorn at 64K lifted NVFP4 to **996,199 targets/s**, up 50.3% from the old 64K path and 5.1% from 32K. MXFP8 also improved. The NVFP4 to MXFP8 ratio fell slightly as the batch grew. Doubling depth improved the ratio by 0.014×. Neither change reached the 1.30× complete-update goal.

The [follow-up profile](profile/README.md) tested interleaved projection packing and fused routing repair. At 64K the combination reached 1,031,079 NVFP4 targets/s and 1.223× MXFP8. The tables below preserve the original controls.

## Batch size on GPU 0

All three runs used four blocks, D768, 128 H128 experts, top-4 and 512 tokens per sequence. Times are milliseconds per complete Muon update, with AdamW on the remaining parameters. Each speedup divides the MXFP8 time by the NVFP4 time.

| Tokens and routing | MXFP8 | NVFP4 | NVFP4 targets/s | F+B speedup | Step speedup | Peak MiB MX / NV |
|---|---:|---:|---:|---:|---:|---:|
| [32K](../run0/precision.json) | 42.55 | 34.57 | 947,820 | 1.296× | 1.231× | 7,505 / 5,850 |
| [64K fallback](base.json) | 112.55 | 98.87 | 662,844 | 1.153× | 1.138× | 13,286 / 10,026 |
| [64K wide](long.json) | 79.64 | 65.79 | 996,199 | 1.240× | 1.211× | 13,286 / 10,026 |

The 64K runs reproduced every observed loss, accuracy and gradient norm, plus all five validation readouts, independently in each precision. The NVFP4 optimizer phase stayed close to 7.7 ms. At 64K, forward and backward together took 58.43 ms compared with twice the 32K cost of 54.82 ms. MXFP8 took 72.45 ms compared with 71.02 ms. This discrepancy points to a fresh profile of the 64K forward and backward schedules before spending more time on batch size. Even eliminating the optimizer entirely would leave the 64K pair short of 1.30×.

### How the router recovered 33 ms

| Isolated graph | Fallback µs | Wide µs | Median paired speedup |
|---|---:|---:|---:|
| One column selection | 902.2 | 88.3 | 10.21× |
| Five dual price rounds with final top-k | 4,737.8 | 773.4 | 6.13× |
| Sinkhorn forward and backward | 5,444.3 | 1,272.5 | 4.28× |

The assignment measurement includes selection and excludes quota repair. The assignment and Sinkhorn savings together project to 32.54 ms over four layers, close to the observed 33.08 ms for NVFP4. The [isolated measurements](columns.json) use synthetic FP32 scores. The complete updates use the model's learned router.

The flat tuner now considers this combination in the first four proposals on the tested 170-SM geometry. It retains the usual timing and correctness checks. The new eligibility is specific to 65,536 rows and 128 experts. Packed independent pools and public defaults are unchanged.

## Depth on GPU 1

| Blocks and params | MXFP8 ms | NVFP4 ms | NVFP4 optimizer ms | F+B speedup | Step speedup | Peak MiB MX / NV |
|---|---:|---:|---:|---:|---:|---:|
| [4, 165.6M](shallow.json) | 41.69 | 33.79 | 7.20 | 1.302× | 1.234× | 7,505 / 5,851 |
| [8, 331.0M](deep.json) | 82.64 | 66.25 | 14.36 | 1.315× | 1.247× | 13,726 / 11,415 |

The optimizer share on NVFP4 rose from 21.3% to 21.7%. Depth adds an expert bank to update for every block. At eight blocks, NVFP4 needs to save 2.69 ms per update to hit 1.30× at the measured MXFP8 speed. The four-block training histories on the two GPUs match exactly. Their validation modes differ and the validation readouts differ slightly. Only compare validation within each pair.

## Numerical scope

| GPU and case | Validation loss MX / NV | Accuracy MX / NV |
|---|---:|---:|
| 0, 64K both schedules | 0.78563 / 0.81026 | 75.27% / 74.58% |
| 1, 32K four blocks | 0.89714 / 0.91933 | 71.99% / 71.39% |
| 1, 32K eight blocks | 0.83345 / 0.85088 | 73.93% / 73.37% |

These are single-seed checks after 524 steps. NVFP4 still trails at equal steps. The 64K pair consumed twice the training data. The [longer matched study](../../learning/README.md) covers the original four-block models.
