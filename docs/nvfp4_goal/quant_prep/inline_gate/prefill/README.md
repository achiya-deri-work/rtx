# Sharing packed inputs during trained E128 prefill

**The combined search improved token-to-logit throughput by 1.68–4.59% over the existing NVFP4 path and 8.85–13.33% over packed MXFP8.** The two NVFP4 paths returned identical logits across 5,120 validation batches. MXFP8 still had slightly lower loss on both trained checkpoints.

```python
with rtx.inference(model, cache_dir="./inference_cache",
                   tune_inline_situ=True, tune_shared_input=True) as frozen:
    frozen(tokens)
    run = torch.compile(frozen, dynamic=False, fullgraph=True)
```

Warm each pool size eagerly before compilation. Both options default to false. The [scope](../../../../inference.md#frozen-situ-experts) covers small square-weight H128 pools. Shared inline schedules require 128-aligned token counts up to 1,024. Larger pools retain the existing schedules.

## Whole model with 64 changing inputs per shape

Each row uses one NVFP4-trained 165.6M decoder, four D768 blocks, top four of 128 H128 experts and an H512 shared expert. AdamW ran on HOME RTX 5090 GPU 0 and Muon on GPU 1. Compare within rows. The first two shapes have one sequence each. The last uses two 512-token sequences in one routing pool.

| Checkpoint | Pool | Shared pack buffers | Prior → joint µs | × prior NVFP4 | × independent inline | × packed MXFP8 | Weakest group × MXFP8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| AdamW | 1×128 | 1 | 1,013 → 969 | 1.046 | 1.001 | 1.106 | 1.094 |
| AdamW | 1×512 | 2 | 1,198 → 1,162 | 1.031 | 1.005 | 1.101 | 1.094 |
| AdamW | 2×512 | 2 | 1,288 → 1,259 | 1.024 | 1.014 | 1.133 | 1.111 |
| Muon | 1×128 | 1 | 1,200 → 1,165 | 1.030 | 0.999 | 1.089 | 1.084 |
| Muon | 1×512 | 2 | 1,363 → 1,326 | 1.028 | 1.003 | 1.097 | 1.089 |
| Muon | 2×512 | 2 | 1,463 → 1,438 | 1.017 | 1.007 | 1.111 | 1.102 |

The joint version beat the prior short-wide NVFP4 implementation in 96 of 96 groups and packed MXFP8 in 96 of 96 groups. At 512 and 1,024 tokens sharing added 0.32–1.42% over independent inline packing, winning 64 of 64 groups. At 128 tokens the incremental gain was inconclusive on AdamW (11/16 wins) and slightly negative on Muon (0/16 wins, −0.15%). For this pool, selecting the quickest combined expert call did not reliably pick the quickest full forward. The 1.68% gain over prior NVFP4 at Muon 1,024 also falls below the earlier 2% criterion for a clear win.

[Joint p50, p95, p99 and weakest groups](joint.csv) · [AdamW timings](joint_timing0.json) · [Muon timings](joint_timing1.json) · [Protocol](protocol.md)

## Where the time went

The [first fused kernel](../tuning/README.md) keeps the routed SiTU intermediate on chip. The dense shared expert still needs a packed input. The independent path scans the same BF16 tokens twice. The new schedules reuse the row scan, or read the dense expert's packed tokens through the routing table. The latter skips repeated BF16 quantization inside each routed CTA. One or two shared-memory buffers feed the gate/up product and all 128 SiTU values stay on chip for down projection. The output combine is unchanged.

In the [separate synthetic study](sharing.csv), sharing only the scan gained 3.95–7.02% over the best independent inline preparation. Sharing the pack gained 5.79–9.47%. Every screened winner used M16, K256 and 16 warps. The packed winner used two buffers on every synthetic case. The production tuner chose one at 128 tokens on trained models. These timings cover the expert pair and combine with fixed assignments. Only the full-model measurements above include routing, attention, embeddings and logits.

The [tuner](../../../../../rtx/autotune/frozen_situ.py) compares independent execution, two-buffer packed reads, shared scan, one-buffer packed reads and the old packed consumer. It requires exact agreement in eager mode and graph replay. All [15 AdamW](joint_trials0.json) and [15 Muon](joint_trials1.json) trials passed. The extra search has its own cache identity. Each 128-aligned pool reuses the chosen plan across all four blocks. The first NVFP4 forward took 8.20–10.30 s with previously selected routed and dense kernels and new sharing trials. After process restart it took 4.76–6.47 s with no new observations. Both times include kernel compilation. Snapshot setup took 1.12 s. The NVFP4 model retained 89.92 MiB of parameters and buffers, versus 163.75 MiB for packed MXFP8. This excludes temporary memory and CUDA Graph pools.

[AdamW setup](joint_cold0.json) · [Muon setup](joint_cold1.json) · [GPU 0 synthetic samples](sharing0.json) · [GPU 1 synthetic samples](sharing1.json)

## Precision controls

The earlier independent inline run included BF16 and a mixed control. The mixed model kept the final QKV and final routed and shared experts in MXFP8. Other projections and experts used NVFP4. This recovered 29–48% of the loss difference between NVFP4 and MXFP8 while running 5.9–8.7% faster than packed MXFP8. The attention core was BF16 throughout. The packed MXFP8 expert control is a benchmark implementation. All placements use the same trained weights within a row.

| Checkpoint | Pool | NVFP4 loss | Mixed loss | MXFP8 loss | BF16 loss | Independent inline × BF16 | Mixed × MXFP8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| AdamW | 1×128 | 0.74507 | 0.74386 | 0.74255 | 0.74221 | 1.166 | 1.060 |
| AdamW | 1×512 | 0.64004 | 0.63934 | 0.63820 | 0.63796 | 1.177 | 1.065 |
| AdamW | 2×512 | 0.63830 | 0.63763 | 0.63655 | 0.63640 | 1.217 | 1.087 |
| Muon | 1×128 | 0.71214 | 0.71102 | 0.70825 | 0.70827 | 1.138 | 1.059 |
| Muon | 1×512 | 0.59837 | 0.59737 | 0.59576 | 0.59536 | 1.164 | 1.076 |
| Muon | 2×512 | 0.59477 | 0.59376 | 0.59208 | 0.59176 | 1.197 | 1.076 |

Loss and accuracy use 1,024 held-out windows per shape. The shorter windows are prefixes of the longer ones. The 5,120 batches across both checkpoints reuse examples across shapes. Timings use four groups of 16 rotating batches per shape, including GPU input copies. Each group gets the four paired orders with four-second gaps, reversed on GPU 1. Speedups aggregate within-group ratios. See the [protocol](protocol.md) for timing definitions and limitations. These results cover single-GPU causal prefill, with no KV-cache decoding, sampling, backward pass or optimizer.

[Loss and accuracy](scores.csv) · [Rotating comparisons](rotating.csv) · [Fixed comparisons](fixed.csv) · [Initial plans](plans.csv) · [First setup 0](cold0.json) · [First setup 1](cold1.json) · [Fixed 0](timing0.json) · [Fixed 1](timing1.json) · [Rotating 0](inputs0.json) · [Rotating 1](inputs1.json)
