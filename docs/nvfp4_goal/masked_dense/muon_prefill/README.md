# Packed bidirectional inference after Muon training

The same step-1,500 NVFP4-trained weights ran through packed NVFP4, packed MXFP8 and BF16. Each comparison includes all blocks, attention and the tied language head. Both packed paths cover QKV, O and SiTU. The BF16 attention core, RMS prenorm, QK RMSNorm, FP32 RoPE, mask locations and tokens are fixed. This measures masked encoder prefill. It gives no evidence about autoregressive decoding.

[Full timings and validation](inference.csv) · [D512](d512/inference.timed.json) · [D1024](d1024/inference.timed.json) · [Archived AdamW pairs](../inference.csv)

| Width | Batch × length | NVFP4 µs | MXFP8 µs | NV / MX speed | NV / BF16 speed | Loss Δ vs MX | Accuracy Δ vs MX, pp |
|---|---|---:|---:|---:|---:|---:|---:|
| 512 | 1 × 128 | 174 | 228 | 1.307× | 1.063× | +0.00847 | +0.082 |
| 512 | 1 × 512 | 209 | 291 | 1.391× | 1.361× | +0.00500 | −0.320 |
| 512 | 8 × 512 | 588 | 784 | 1.334× | 1.920× | +0.00461 | −0.157 |
| 512 | 16 × 512 | 1,089 | 1,488 | 1.366× | 2.107× | +0.00423 | −0.304 |
| 1024 | 1 × 128 | 265 | 475 | 1.792× | 1.358× | +0.00629 | −0.020 |
| 1024 | 1 × 512 | 398 | 663 | 1.667× | 2.010× | +0.00240 | −0.132 |
| 1024 | 8 × 512 | 1,699 | 2,743 | 1.606× | 2.883× | +0.00310 | −0.086 |
| 1024 | 16 × 512 | 3,172 | 5,158 | 1.614× | 2.931× | +0.00266 | −0.066 |

NVFP4 increased loss relative to MXFP8 in all eight comparisons. At length 512, scores cover the same 19,712 masked targets with different batching. The 128-token prefixes contain 4,892 targets. These validation windows overlap. The deltas isolate the effect of changing the inference format on the same learned weights. They cannot measure the training quality gap.

## Costs and controls

| Model and HOME RTX 5090 | Resident NV / MX / BF16 MiB | First use NV / MX, s | Fresh reload NV / MX, s |
|---|---:|---:|---:|
| D512, GPU 0 | 10.72 / 18.81 / 35.52 | 37.95 / 184.60 | 6.43 / 5.03 |
| D1024, GPU 1 | 53.29 / 96.41 / 185.54 | 40.38 / 175.51 | 7.64 / 4.71 |

First use sums the four eager first calls with an empty tuning cache. Reload uses the same cache in a new process. Snapshot construction and fullgraph compilation are separate costs in the JSON. The extensive policy allows 64 trials per search with a 180-second soft limit. The formats have different candidate sets. Every cached schedule, observation log and eager output hash survived reload. Compiled CUDA graph logits matched the compiled callable exactly before and after timing on 16 distinct inputs per shape.

Both controls were paired separately against NVFP4. Four groups followed ABBABAAB, BAABABBA, BAABABBA, ABBABAAB, with four-second gaps, reversed assignment on GPU 1 and rotating shape order. Each sample covers 16 device input copies and CUDA graph replays. Speed is the median of four within-group latency ratios. The CSV reports pooled p50, p95 and p99 over 16 sample means per arm. Times exclude setup, validation and host transfers.

The [D512](d512/checkpoint.json) and [D1024](d1024/checkpoint.json) manifests tie training state and RNG checks to the step-1,500 archives. Both AdamW model hashes matched the earlier frozen comparisons exactly, so those timings were reused. The two optimizers used different boards for inference at each width. Do not attribute performance differences to the optimizer.

## Reproduce

Use the [D512](../stack/README.md) and [D1024](../stack1024/README.md) training and restart instructions first. Set `training` to the directory containing the two optimizer folders at the chosen width. Use board 0 for D512 and board 1 for D1024. The evaluator strictly maps the two SiTU parameter names, verifies all training readings and checks the original compiled validation score before packing.

```bash
export CUDA_VISIBLE_DEVICES="$board"
dir="$out/d$width"
mkdir -p "$dir"
python -P -m benchmarks.check_dense_stack_weights "$width" "$training/adamw/state.pt" "$training/muon/state.pt" "$dir/checkpoint.json"
args=("$board" 741 "$training/muon/state.pt" "$dir/cache" --dense "$width" --stack-opt muon)
python -P -m benchmarks.qualify_masked_inference "${args[@]}" "$dir/inference.cold.json"
python -P -m benchmarks.qualify_masked_inference "${args[@]}" "$dir/inference.timed.json" --reload "$dir/inference.cold.json"
```

After both widths, run `python -P -m benchmarks.report_dense_inference --muon-stack "$out"`. The archived table can be regenerated with `out=docs/nvfp4_goal/masked_dense/muon_prefill`.
