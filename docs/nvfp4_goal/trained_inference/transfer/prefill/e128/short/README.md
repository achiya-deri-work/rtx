# Short E128 prefill with 16-row expert tiles

The [mixed precision follow-up](mixed/README.md) compares five placements on the same checkpoints and checks how the speedups change across 64 additional timing inputs.

**Full-model throughput increased 3.95–5.58% over the previous NVFP4 path.** Packed NVFP4 beat packed MXFP8 in all 16 interleaved groups at 128 and 512 tokens. On these two checkpoints, the new schedule preserved the prior eager and compiled output hashes, held-out loss and accuracy. MXFP8 still had lower loss and higher accuracy on both models.

[Latency and group ranges](latency.csv) · [Quality, storage and setup](scores.csv) · [First-hit measurements](trials.csv) · [Generated code statistics](code.json)

| Trained with | Tokens | Prior → new NVFP4 µs | vs prior NVFP4 | vs MXFP8 | vs BF16 | NVFP4 / MXFP8 loss |
|---|---:|---:|---:|---:|---:|---:|
| [AdamW](timing0.json) | 128 | 1058 → 1002 | 1.056× | 1.060× | 1.196× | 0.74507 / 0.74255 |
| AdamW | 512 | 1254 → 1204 | 1.041× | 1.064× | 1.130× | 0.64004 / 0.63820 |
| [Muon](timing1.json) | 128 | 1302 → 1253 | 1.039× | 1.021× | 1.047× | 0.71214 / 0.70825 |
| Muon | 512 | 1427 → 1372 | 1.040× | 1.069× | 1.144× | 0.59837 / 0.59576 |

These are complete causal prefill measurements from GPU-resident token IDs through logits on the [four-layer D768 model](../README.md). One sequence per batch. Both checkpoints trained in NVFP4 with seed 711 for 3,000 updates. Each ran on its original HOME RTX 5090, AdamW on GPU 0 and Muon on GPU 1. Compare within rows. The checks cover 1,024 held-out windows, with 131,072 targets at 128 and 524,288 at 512. The 128-token windows use prefixes of the longer windows. The measurements exclude KV-cache decoding, sampling, host transfers and setup.

## What changed

For top four and 128 experts, 128 tokens give four slots per expert, and 512 give sixteen. The [new warp kernel](../../../../../../../rtx/kernels/situ_short_bank.py) reads packed token rows directly through the routing tables. Each warp computes a 16-row tile using native SM120 block-scaled NVFP4 instructions. It applies the FP32 SiTU function and 4/6 selection with the original order. The down projection writes 16 BF16 rows per expert and the original FP32 reduction uses that stride. At E128 D768 this takes the down output from 24 MiB to 3 MiB. The gate retains its original packed scale layout. Snapshot parameter and buffer storage stays at 89.92 MiB. The temporary size change describes one buffer, not peak allocated memory.

The [inference tuner](../../../../../../../rtx/autotune/frozen_situ.py) can try both a loop and a fully unrolled gate. The existing three plans remain available. Only eligible shapes have an updated cache identity. Both cards selected the unrolled schedule on all four layers at both lengths. Its isolated first-hit measurement was 1.50–1.64× the best previous candidate at the same search. These trial times are for schedule selection. The held-out paired comparisons above are the speed evidence. The 512-token unrolled gate uses 106 registers per thread, the loop uses 118 and down uses 46. None of the inspected binaries had local loads or stores.

## Setup and controls

The [first GPU 0](cold0.json) and [first GPU 1](cold1.json) processes used copies of the original journals. Each appended exactly ten expert trials and four input-sharing trials. All passed. First NVFP4 calls took 11.5–11.6 seconds at 512 tokens and 7.3–7.5 seconds at 128. Fresh processes reloaded the selected plans without additional tuning, with first calls of 6.5–6.6 and 5.1–5.2 seconds respectively. Winner reuse still pays for kernel compilation. Prior NVFP4 schedules came from the archived run, with the same shared and reuse decisions.

Each arm ran an independent static fullgraph compile and CUDA Graph. We checked replay on changed inputs, then verified all archived validation scores and first-batch hashes and checked the replay hashes again after timing. We used ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps, reversed labels on GPU 1 and 16 replays per observation. Each row compares the new NVFP4 graph directly with each control. Speedups use the median of four within-group ratios. Latencies shown are pooled medians from the prior NVFP4 comparison.

## Reproduction

Use the [parent study](../protocol.md) environment, snapshots and original tuning journals. Run from the repository root. Set `work` to their location. Keep the original journals unchanged.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
for i in 0 1; do
    export CUDA_VISIBLE_DEVICES="$i"
    opt=adamw
    if ((i)); then opt=muon; fi
    cp -r "$work/cache$i" "$out/cache$i"
    python -m benchmarks.situ_short_bank "$opt" "$work/$opt.pt" "$out/cache$i" "$out/cold$i.json"
    python -m benchmarks.situ_short_bank "$opt" "$work/$opt.pt" "$out/cache$i" "$out/timing$i.json" --reload "$out/cold$i.json"
done
python -m benchmarks.report_situ_short_bank "$out"
python -m benchmarks.inspect_situ_short_bank "$out/code"
python -m pytest -q tests/test_situ_short_bank.py tests/test_frozen_situ.py tests/test_frozen_banks.py
```
