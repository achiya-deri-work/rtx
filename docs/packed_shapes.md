# Full updates on five bidirectional encoders

[Measurements and schedules](packed_shapes.json.gz) · [Benchmark](../benchmarks/packed_recovery.py) · [E128 changes](packed_recovery.md)

All cases use sequence length 512, dense bidirectional MXFP8 attention,
64-wide heads, QK RMSNorm, FP32 rotary tables and packed QKV prenorm.
Each precision uses the same masked byte inputs and model dimensions,
balanced tuning, full-objective compilation, captured training and matrix
updates, global clipping and FP32 optimizer states. Muon treats Q/K/V
heads separately. These are synthetic throughput comparisons. Validation
accuracy and convergence require separate runs.

| Model | Width × depth | Tokens | MLP or experts | Shared width |
|---|---:|---:|---|---:|
| dense512 | 512 × 8 | 8,192 | 1,536 | — |
| dense1024 | 1,024 × 8 | 8,192 | 2,560 | — |
| moe303 | 768 × 8 | 15,360 | top 4 of 60 × 256 | — |
| e128 | 768 × 8 | 32,768 | top 4 of 128 × 128 | 512 |
| moe1b | 1,024 × 12 | 12,800 | top 4 of 100 × 256 | — |

The two recipes change both projection precision and feed-forward
activation. MXFP8 uses SwiGLU and NVFP4 uses SiTU. E128 uses its specialized
router, directional 1×16 H128 weight fits, rotation size 16, hidden route gradients,
delayed expert scales and joint input preparation when selected. The H256
MoEs use the sequence router and standard output route gradients, rotation
size 128 and current scales in this baseline. The [H256 follow-up](packed_h256.md)
measures independent 1×16 fits in both orientations with delayed publication.
Differences between rows cannot isolate expert count
or sparsity.

## Timing method

GPU 0 ran Muon and GPU 1 ran AdamW on two RTX 5090s. Compare the two
precisions within each row. Each pair uses one GPU, alternating three warmup
steps per arm followed by ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with
four seconds between groups. A is MXFP8 and B is NVFP4. Each sample
covers one synchronized full update. The speedup is the reciprocal of
the median of the four B/A group latency ratios. The latency columns are
medians of 16 samples per arm. The phase columns use six separate CUDA
event checks after timing. Independent medians need not sum to wall time.
E128 reuses the [matching measurements](packed_recovery.json.gz).

For the 1B model, the two complete states exceeded VRAM during graph
capture. The benchmark releases warmup gradients and keeps independent
FP32 moment histories for the two arms in host memory. It restores the
active history into a common GPU allocation before starting the timer
and synchronizes at each boundary. This measures a GPU-resident update,
excluding transfers. It cannot predict throughput with optimizer offload.
Each model fits by itself. The [staging test](../tests/test_packed_benchmark.py)
compares every master and moment to separate resident optimizers after each
of 16 interleaved steps on a small projection.

## Whole update and phase breakdown

| Model and optimizer | MXFP8 ms | NVFP4 ms | Paired speedup | Group range | F+B speedup | Optimizer ms, MX / NV |
|---|---:|---:|---:|---:|---:|---:|
| dense512-Muon | 12.83 | 10.95 | 1.171× | 1.171–1.172 | 1.329× | 5.15 / 5.22 |
| dense512-AdamW | 8.44 | 6.60 | 1.279× | 1.278–1.281 | 1.338× | 0.99 / 1.03 |
| dense1024-Muon | 33.37 | 26.68 | 1.252× | 1.248–1.255 | 1.544× | 14.34 / 14.39 |
| dense1024-AdamW | 20.48 | 13.99 | 1.462× | 1.458–1.463 | 1.542× | 2.39 / 2.36 |
| moe303-Muon | 51.51 | 49.18 | 1.045× | 1.039–1.054 | 1.074× | 14.52 / 14.46 |
| moe303-AdamW | 45.59 | 41.51 | 1.093× | 1.059–1.120 | 1.114× | 7.34 / 7.28 |
| e128-Muon | 77.50 | 62.55 | 1.239× | 1.237–1.241 | 1.311× | 14.62 / 14.54 |
| e128-AdamW | 69.79 | 53.68 | 1.299× | 1.292–1.300 | 1.343× | 8.04 / 7.64 |
| moe1b-Muon | 118.82 | 114.96 | 1.034× | 1.030–1.036 | 1.054× | 48.35 / 48.39 |
| moe1b-AdamW | 92.28 | 88.24 | 1.044× | 1.042–1.046 | 1.053× | 23.31 / 23.56 |

## Routed expert scheduling

These are isolated first-block training trials on GPU 0, excluding the router and shared expert. Each winner was measured during balanced tuning. The times describe the candidates available to the tuner. They are separate from the complete model timings above.

| Model | Routed rows per expert | MXFP8 forward / backward µs | NVFP4 forward / backward µs | NVFP4 schedules measured |
|---|---:|---:|---:|---:|
| moe303 | 1,024 | 405 / 768 | 254 / 843 | 2 |
| e128 | 1,024 | 681 / 1451 | 330 / 860 | 10 |
| moe1b | 512 | 428 / 883 | 290 / 1013 | 2 |

## E128 on the original boards

| Optimizer and implementation | MXFP8 ms | NVFP4 ms | Speedup | F+B ms, MX / NV | Update ms, MX / NV |
|---|---:|---:|---:|---:|---:|
| Muon, archived trainer | 73.32 | 54.04 | 1.357× | 61.28 / 42.16 | 11.98 / 11.81 |
| Muon, packed API | 76.41 | 60.32 | 1.266× | 61.69 / 45.81 | 14.23 / 14.00 |
| AdamW, archived trainer | 70.54 | 51.32 | 1.374× | 63.10 / 44.06 | 7.41 / 7.25 |
| AdamW, packed API | 70.76 | 54.87 | 1.295× | 62.84 / 46.92 | 8.06 / 8.06 |

The [archived replay](packed_gram.md) used seed 742 on masked data, averaged
93 updates per timing window and used its own tuned trainer with BF16
attention and SiTU in both arms. Only routed weights used the new optimizer
writer there. The packed API test uses a repeated synthetic batch and one
update per window. The second E128 pair places each optimizer on the same
physical GPU UUID as the archive. Board assignment, thermal conditions and
selected schedules can all affect results. This is a comparison between
implementations, not a controlled regression test of a single kernel.

On the original Muon board, the model phase saves 15.87 ms with NVFP4,
down from 19.13 ms. The update phase saves 0.23 ms, compared with 0.17 ms
in the archived replay. Both optimizers do more work in the general API,
but the narrowing of the **absolute** speed advantage occurs predominantly
in forward and backward. The same-board AdamW comparison shows a similar
pattern. In the [earlier general API screen](packed_gram.md) the E128
ratios were 1.212× and 1.188× for AdamW and Muon, respectively, measured
in separate runs.

## Reproduction

Use one idle RTX 5090 per command, with a separate output root per board.
For the Muon board, use the same shape and include `head` in both recipes.
The complete invocation for each pair is in its metadata. CUDA graph pools
can require more memory than the reported live allocations.

```bash
python -m benchmarks.packed_recovery /tmp/shapes0 dense512 mx+clip+release+whole+prenorm+head clip+release+whole+prenorm+head+auto --model dense512 --optimizer Muon
python -m benchmarks.packed_recovery /tmp/shapes1 dense512 mx+clip+release+whole+prenorm clip+release+whole+prenorm+auto --model dense512 --optimizer AdamW
```
