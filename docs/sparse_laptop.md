# Training a 303M sparse encoder on 8 GB laptops

20 December 2026 · [Raw metrics, timing distributions and GPU samples](sparse_laptop.json.gz) · [Optimizer study](sparse_speed.md)

Both laptops trained the full model at 7,680 tokens per update without offload.
Use `--attention mxfp8 --execution compact --trim-warmup` on an 8 GB GPU.
The 5070 also finished with FP32 expert moments, with just 137 MiB free
according to CUDA after capture. The 5060 was also driving graphics and
had less memory available, so it only ran compact.

## Measurements

Each run covered 256 AdamW updates on 1,966,080 input bytes, plus validation
on 36,790 masked targets at steps 0, 128 and 256. The initial parameters,
validation fingerprint and final masked training stream match the seed 841
desktop study. These short runs establish fit and early learning. One seed
cannot establish a convergence difference. Power, display use and clocks
varied between runs, so treat throughput as a range for planning.

| Laptop | Attention | Expert moments | Run | k tok/s | Step p50 / p95 / p99 (ms) | Peak allocated / reserved (GiB) | CUDA free after capture (MiB) | Validation bits | Accuracy |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 5070 | BF16 | BF16 | control | 73.7 | 104.2 / 106.7 / 106.8 | 5.01 / 6.28 | 791 | 2.410 | 52.34% |
| 5070 | MXFP8 | BF16 | mx1 | 82.4 | 93.2 / 97.4 / 97.6 | 4.61 / 5.88 | 1237 | 2.431 | 52.06% |
| 5070 | MXFP8 | BF16 | mx2 | 80.6 | 95.3 / 98.6 / 98.8 | 4.61 / 5.65 | 1237 | 2.431 | 51.90% |
| 5070 | MXFP8 | FP32 | wide2 | 77.2 | 99.4 / 104.7 / 106.6 | 5.66 / 6.72 | 137 | 2.418 | 52.30% |
| 5060 | BF16 | BF16 | control | 50.4 | 152.3 / 161.5 / 161.7 | 5.01 / 6.28 | 293 | 2.429 | 52.07% |
| 5060 | MXFP8 | BF16 | mx1 | 51.6 | 148.9 / 159.6 / 163.9 | 4.61 / 5.88 | 574 | 2.420 | 51.92% |

The 5060 disconnected during a second compact run. Only completed runs
with verified logs are included.

Throughput is the median of twelve 16-update windows after step 64.
Percentiles are over window means. Timing covers CPU batch preparation,
transfer, forward, backward, gradient clipping, update and synchronization.
Compilation, validation and checkpoint writes are excluded. The archive
includes startup and training wall times, allocator stats, per-layer metrics
and half-second GPU samples. CUDA and WSL device memory readings can differ.
Peak PyTorch memory covers startup and training, including probes.

The control and first MXFP8 runs used the same diagnostics. The first
FP32-state attempt ran out of memory during the step 128 validation probe.
The retry and compact repeats reuse the optimizer's weight maxima, use
FP32 reductions on BF16 inputs and release unused buffers outside the graphs.
The diagnostic changes leave training math unchanged.

## Recipe

- Eight bidirectional D768 blocks, 12 heads of width 64. Each routing pool
  holds 15 independent 512-byte sequences. The model has 302,625,040
  parameters with 38,383,888 active per token.
- Combined BF16 QKV projection, fused QK RMSNorm and split-half RoPE,
  MXFP8 attention, row-scaled MXFP8 output and MXFP8 output projection
  with fused BF16 residual. Projection backward uses BF16 at this head
  count. The control uses BF16 SDPA. Neither arm learns QK gains.
- Sixty H256 SwiGLU experts, top four, 512 slots per expert. NVFP4 forward
  and MXFP8 backward, cached FP32 Sinkhorn with wide routing, fused expert
  AdamW and FP32 master weights. Compact stores the 16 expert moment pairs
  in BF16. All other moments and optimizer arithmetic stay FP32.
- Fullgraph compilation and separate CUDA graphs for model and optimizer.
  Each graph consumes one fixed pool per step. No gradient accumulation.
  The CUDA tests check sequence isolation, input and weight gradients,
  and the attention update before adding the residual. Its relative L2
  difference from BF16 was about 6.3% at initialization on both laptops.

## Reproduce

Use the repository environment with Torch 2.15.0+cu132, CuTe DSL 4.9 and
Python and CUDA development headers. Start with the study's uint16 FineWeb
corpus. The preparation command verifies each selected window byte for byte.
The small file only serves this schedule and seed. Use the original corpus
for other studies and separate held-out document evaluation.

```bash
python -m benchmarks.sparse_laptop prepare training_data/byte150/fineweb.npy windows.npy
PYTORCH_ALLOC_CONF=expandable_segments:True CUTE_DSL_USE_EXTENSION_COMPILER=1 \
  python -m benchmarks.train_sparse_mlm runs/mx swiglu --corpus windows.npy \
  --attention mxfp8 --execution compact --trim-warmup --steps 256 --seed 841 \
  --eval-every 128 --val-batches 32 --save-every 256 --log-every 16
```

Use a fresh output directory for each run. Allow disk space for a full
training checkpoint and the best validation model. For the archive builder,
group runs under `<root>/<device>/<run>/`, with `swiglu/` from the trainer,
the process exit status in `exit` and headerless `gpu.csv` from
`nvidia-smi --query-gpu=timestamp,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw,clocks.sm --format=csv,noheader,nounits -lms 500`.
Run `python -m benchmarks.sparse_laptop report <root> results.json.gz`.
