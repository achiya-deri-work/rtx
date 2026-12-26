# D512 training quality at equal targets and equal GPU time

[Interactive curves](index.html) · [All readouts](points.csv) · [Late means](late.csv) · [Timing and memory](runtime.csv) · [Endpoint crossings](endpoints.csv) · [Short performance runs](../README.md)

**NVFP4 improved loss and accuracy on all 20 late equal-time comparisons.** At equal targets, MXFP8 had lower mean loss and higher mean accuracy for all four pairs. The longest time mismatch was 0.069%. Muon gave better absolute validation quality than AdamW in the same batch and precision at 1,200 steps, even though AdamW ran more updates per second.

| Recipe | Targets/s MX → NV | Speed | Warm peak MiB MX → NV | Extra NV steps at final time |
|---|---:|---:|---:|---:|
| [Muon 16K](d512-m16-1.json) | 498,454 → 648,028 | 1.3001× | 4,694 → 4,423 | 357 |
| [Muon 32K](d512-m32-0.json) | 508,676 → 671,318 | 1.3197× | 8,694 → 8,130 | 379 |
| [AdamW 16K](d512-a16-1.json) | 569,427 → 772,364 | 1.3564× | 4,630 → 4,604 | 425 |
| [AdamW 32K](d512-a32-0.json) | 543,097 → 734,654 | 1.3527× | 8,396 → 8,316 | 419 |

The speed column covers updates 6 through 1,200 in each format. The 16K Muon result is marginal. Including the NV extension through its final equal-time checkpoint gives 1.2991× on that pair.

## Late validation

Each entry averages five evaluations at MXFP8 updates 1,000 through 1,200. Loss is cross-entropy per byte. Accuracy measures next-byte prediction. Each comparison uses native precision. Differences subtract MXFP8 from NVFP4.

| Recipe | Equal targets Δ loss | Equal targets Δ accuracy | Equal time loss MX → NV | Equal time accuracy MX → NV |
|---|---:|---:|---:|---:|
| Muon 16K | +0.00944 | −0.284 pp | 0.70625 → 0.67909 | 77.75% → 78.54% |
| Muon 32K | +0.00826 | −0.224 pp | 0.63801 → 0.61987 | 79.73% → 80.28% |
| AdamW 16K | +0.00519 | −0.103 pp | 0.86432 → 0.80996 | 73.00% → 74.69% |
| AdamW 32K | +0.00842 | −0.219 pp | 0.78179 → 0.73697 | 75.44% → 76.86% |

At equal tokens, evaluating both models in BF16 reduced the loss gap to 0.00505, 0.00363, 0.00294 and 0.00577 respectively. Part of the difference therefore persists in the weights. With the extra data at equal time, the mean loss advantage survived both common BF16 and common MXFP8 readouts in all four pairs.

## Time to match the MXFP8 endpoint

Use loss and accuracy at MXFP8 step 1,200 as a joint target. Report the first recorded NVFP4 evaluation that meets both thresholds and continues to meet them at every later observation. This is a sampled crossing. The exact crossing between checkpoints is unknown.

| Recipe | MX seconds | NV step | NV seconds | Time saved |
|---|---:|---:|---:|---:|
| Muon 16K | 39.28 | 1,297 | 32.67 | 16.8% |
| Muon 32K | 76.98 | 1,448 | 70.50 | 8.4% |
| AdamW 16K | 34.38 | 1,353 | 28.60 | 16.8% |
| AdamW 32K | 72.10 | 1,417 | 63.02 | 12.6% |

## Protocol

The same 48,385,024-parameter byte decoder runs on two HOME RTX 5090s with Torch 2.15 and CuTe DSL 4.9. GPU 1 uses seed 714 with 32 sequences of 512 bytes. GPU 0 uses seed 713 with 64 sequences. Each batch size has one seed. Do not attribute differences between batch sizes to batch alone. At a given size both optimizers and both formats start with the same weights, training targets and holdout. The final 1,024 examples of the local TinyStories stream supply 524,288 held-out prediction targets, disjoint from the longest training extension.

Each of the 16 blocks uses D512, eight 64-wide heads, H1280 SiTU, RMS prenorm, QK normalization, FP32 compact RoPE tables and BF16 causal SDPA. QKV, O, gate/up and down use the named precision in forward and backward. Both use BF16 tied embeddings, ordered gradient accumulation, FP32 masters, global clipping to 1 and a constant 0.0003 learning rate. NVFP4 uses 4/6 forward quantization, stochastic gradient preparation, [SiTU panels](../../adjoint/README.md) and [fused rotary backward](../README.md). The [later forward raster](../stripes/README.md) is a separate study.

[Muon](../../../../../../../../../benchmarks/train_d512_learning.py) applies five Newton–Schulz iterations with per-head QKV and separate gate and up matrices. The remaining parameters use AdamW. Both precision arms share a verified cuBLASLt solver. The 16K head algorithm changed from the short run. Each arm reproduced its own archived 53-step initialization, plans, metrics, final state and random state. [All-AdamW](../../../../../../../../../benchmarks/train_d512_adamw.py) uses fused Torch AdamW with betas 0.9 and 0.95, decay 0.1 on matrices and zero on vectors. Each arm reproduced an independent 53-update control using the previous embedding reduction and separate rotary backward.

The first five steps precede timing. CUDA events measure fullgraph-compiled, captured training updates including input copies, loss, backward, clipping, optimizer, refresh and metrics. The order alternates between chunks of at most 50 updates. Timings exclude compilation, autotuning, validation, host logging and file I/O. Runtime percentiles describe per-update averages of 25 chunks per arm through step 1,200. Reported setup and peak memory cover construction and capture with previously chosen schedules, excluding the independent control runs.

The [audit](../../../../../../../../../benchmarks/report_d512_learning.py) checks data digests, finite training and validation metrics, matching starting weights, prefixes and timing intervals. Held-out evaluation uses training precision and common BF16 and MXFP8 paths on identical live parameters. Evaluation preserves CUDA randomness. Equal-time evaluation spends additional targets from the same stream and allows 0.2% deviation from the recorded time. The five late checkpoints are correlated observations. These data cannot demonstrate equivalence across seeds or datasets.

## Reproduction

Use the [original environment](../../README.md#reproduce) and a fresh destination per job. Each AdamW command uses the corresponding Muon case name to load that board's verified model and schedules. Run one job per GPU at a time. The report reads the four archived JSON files in this directory.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.train_d512_learning d512-m16-1 /tmp/d512-m16-1.json
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.train_d512_adamw d512-m16-1 /tmp/d512-a16-1.json
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_d512_learning d512-m32-0 /tmp/d512-m32-0.json
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_d512_adamw d512-m32-0 /tmp/d512-a32-0.json
python -m benchmarks.report_d512_learning
```
