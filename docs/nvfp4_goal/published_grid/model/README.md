# H128 optimizer summaries in complete decoder updates

[The CuTe Muon follow-up](muon/README.md) improved complete NVFP4 training by 20.3–29.4% with the faster router held fixed. Both precision arms reproduced their original training metrics with the new solver.

Reusing the current BF16 expert weight maxima improved training throughput by **0.42–0.79%** in four matched comparisons. All 16 timing groups favored reuse. The model gains were smaller than the isolated [expert measurements](../README.md). The benefit depends on an optimizer that already writes BF16 weights. Recomputing summaries separately would add a full bank read.

[Raw sample distributions and phase measurements](timings.csv) · [Training harness](../../../../benchmarks/compare_situ_published_model.py) · [Audit](../../../../benchmarks/report_situ_published_model.py)

## Same NVFP4 calculation

The control scans both weight banks inside the layer. The candidate produces the maxima when writing the updated weights, then uses a single grid for both weight packs and token scatter. Both paths use the same GEMM schedules, per-call dynamic factors, square 4/6 weight scaling, RHT16 and MS-EDEN backward. Maxima still need initialization after creating or restoring the weights. A warp records one BF16 value per 128 weights. The four banks of gate/up and down pairs need 1.50 MiB for E64 or 2.25 MiB for E128.

| Model | Optimizer | Median ms scanning → reuse | Throughput change | Group range |
|---|---|---:|---:|---:|
| [E64](pum64adamwrescan1.json) | AdamW | 11.036 → 10.986 | +0.46% | +0.41–0.48% |
| [E64](pum64muonrescan1.json) | Muon | 17.384 → 17.310 | +0.42% | +0.38–0.44% |
| [E128](pum128adamwrescan0.json) | AdamW | 16.421 → 16.294 | +0.79% | +0.76–1.25% |
| [E128](pum128muonrescan0.json) | Muon | 25.623 → 25.485 | +0.47% | +0.39–0.57% |

Every training loss, next-byte accuracy and pre-clip gradient norm agreed exactly across the two NVFP4 paths for 524 steps per pair. At steps 12, 140, 268, 396 and 524 the harness also checked model weights, FP32 masters, optimizer state, CUDA RNG progression, fresh peak reductions and mean held-out loss and accuracy. The state checks ran on the GPU. The JSON files contain the scalar histories and input hashes. Each file is written only after the checks pass.

## End-to-end precision comparison

The MXFP8 arm uses MXFP8 in both directions for the routed experts, shared SiTU, QKV and O. The NVFP4 arm uses NVFP4 in both directions for the same components with optimizer summaries. In both cases the attention core is BF16. Routing, loss and optimizer work are included. The NVFP4 histories matched the preceding experiment exactly, including in a separate process. **None of these complete updates reaches 1.30×.**

| Model | Optimizer | Targets/s MX → NV | Speed | Resident MiB MX → NV | Validation loss MX → NV | Accuracy MX → NV |
|---|---|---:|---:|---:|---:|---:|
| [E64 124M](pum64adamwmx1.json) | AdamW | 337,912 → 372,233 | 1.104× | 2,154 → 2,002 | 1.27561 → 1.27332 | 61.63 → 61.69% |
| [E64 124M](pum64muonmx1.json) | Muon | 221,812 → 236,332 | 1.065× | 1,596 → 1,441 | 1.15978 → 1.17459 | 65.07 → 64.39% |
| [E128 166M](pum128adamwmx0.json) | AdamW | 462,771 → 501,587 | 1.083× | 2,862 → 2,632 | 1.05693 → 1.05452 | 67.25 → 67.58% |
| [E128 166M](pum128muonmx0.json) | Muon | 304,466 → 320,903 | 1.054× | 2,169 → 1,942 | 0.99117 → 1.00924 | 69.46 → 69.03% |

Loss and accuracy refer to step 524 at equal data. One seed per shape gives an early learning check. AdamW had small endpoint differences and Muon favored MXFP8 in both pairs. E64 worsened from step 396 to 524 for both formats. These runs cannot establish convergence parity or equal-time quality.

### Where the time goes

The separate diagnostic graph used external events on 16 additional updates after four warmups. It revisited the first 20 training batches after the final evaluation. These medians include instrumentation and exclude input copying. Use the interleaved measurements above for throughput.

| Model | Optimizer | Forward ms MX → NV | Backward ms MX → NV | Clip and update ms MX → NV | NV optimizer share |
|---|---|---:|---:|---:|---:|
| E64 | AdamW | 3.94 → 3.58 | 5.40 → 4.68 | 3.03 → 3.03 | 27% |
| E64 | Muon | 4.00 → 3.61 | 5.41 → 4.68 | 9.61 → 9.58 | 54% |
| E128 | AdamW | 6.20 → 5.85 | 7.93 → 7.01 | 3.78 → 3.78 | 23% |
| E128 | Muon | 6.49 → 6.07 | 7.95 → 7.04 | 13.00 → 13.00 | 50% |

The full forward and backward together improve by only 1.10–1.14×. Even eliminating optimizer time in **both** arms would leave a substantial gap to 1.30×. Reducing Muon cost would improve absolute throughput for both formats.

### Kernel traces

[Kernel counts and summed durations](trace.csv) come from separate Nsight Systems replays. They cover steps 13–24 on E64 AdamW and E128 Muon. Both traces reproduced the first 24 training losses, accuracies and gradient norms exactly in each format. The report attributes every kernel using tagged graph launches. For each short name it lists the median summed time across 12 steps and the range of launch counts. The conditional quota repair loop needs different numbers of iterations as the data changes. Generic kernel names can include several operations, and overlapping kernels can double count time.

| NVFP4 model | Named routing kernels | Of which Sinkhorn columns | Quantiles | Joint expert pack and scatter |
|---|---:|---:|---:|---:|
| E64 AdamW | 2.06 ms | 1.10 ms | 0.37 ms | 0.19 ms |
| E128 Muon | 4.38 ms | 2.45 ms | 0.76 ms | 0.30 ms |

The named routing total omits surrounding Torch and Inductor work. The corresponding totals in MXFP8 are 2.07 and 4.39 ms. On E128, the two Sinkhorn column kernels alone cost more than the measured reduction in full step time from changing precision. The routing configuration therefore deserves attention for both formats.

## Workload and interpretation

- Four causal decoder blocks with QK normalization, FP32 rotary tables and rotation, pre-RMSNorm, tied byte embeddings, 64 channels per head and BF16 attention. Attention has 512 tokens per sequence. Each block includes a balanced router, top-k weighted expert combination and an H512 shared SiTU expert. Linear weights and embeddings use a 0.02 normal truncated at ±2 standard deviations. Residual projections divide that standard deviation by √8.
- GPU 1 runs D1024 with 64 experts of gated width 128, eight routes per token, 512 assignments per expert and 4,096 local tokens. GPU 0 runs D768 with 128 experts, four routes per token, 256 assignments per expert and 8,192 local tokens. Each model is measured on one RTX 5090. Compare formats within each row.
- Seed 711, local TinyStories training bytes from the beginning of the file, 16 disjoint batches from the end for validation, and identical initial weights. Validation uses each model's own precision. All runs use 524 updates and constant LR 0.0003, weight decay 0.1 and global gradient clipping at 1. The Muon recipe uses five BF16 Newton–Schulz iterations with Nesterov momentum 0.95 and AdamW RMS matching. It separates QKV by head, gate from up and experts from each other. The remaining hidden linears also use Muon. AdamW handles embeddings, norms and router parameters. The AdamW-only recipe uses betas 0.9 and 0.95 throughout. Expert writeback uses CuTe in both recipes.
- The optimizer uses the general batched PyTorch Muon solve. The specialized E60 H256 solver uses a different bank geometry. The fixed schedules here isolate the cost of changing the expert weight scan. MXFP8 uses the same expert plan as the layer study and the first vectorized projection schedule. NVFP4 uses the recorded H128 plan and K256 projections. These are pinned recipes without a fresh model-wide autotune.
- Torch 2.15.0+cu132 compiles forward and backward with fullgraph Inductor. The outer CUDA graph includes global clipping, optimizer and refresh. The first 12 updates include compilation, warmup and capture. Timing covers the next 512 steps in 16 intervals of 32 updates per arm. The group orders are ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps. GPU 1 reverses the arm labels. Ratios use the reciprocal median of group candidate/control time ratios. The timings exclude startup, validation and disk I/O. Percentiles describe intervals. Resident memory is the incremental allocated storage after warmup and includes graph state. It is sensitive to capture order and does not measure peak memory.
- The CuTe Muon writeback reproduced a batched PyTorch BF16 reference exactly in [the optimizer test](../../../../tests/test_situ_published_model.py). Running singleton Torch Muon on each logical matrix gave the same momentum buffers. The relative L2 difference in the update ranged from 1.75% to 1.81% on the small D256 fixture. The batched Newton–Schulz calculation explains this difference. Both precision arms use the same batched optimizer.

## Faster routing in both formats

Changing only the routing configuration to `flat_row_backend="warp_cached"` and `qb_backend="native_warp_wide"` retains eight forward and backward shards and the existing repair policy. The first setting caches uniform column partitions and splits the output pass across more CTAs. The second uses a wider parallel selection for the quota-balancing thresholds. The [router tuner](../../../../rtx/autotune/routing.py) already proposes this combination with nearby quota settings. This model harness previously pinned a slower configuration with tuning disabled. Public defaults are unchanged.

| Model and optimizer | MX targets/s | NV targets/s | NV/MX | Minimum group |
|---|---:|---:|---:|---:|
| [E64 AdamW](pum64adamwmx1wide.json) | 374,617 | 417,189 | 1.115× | 1.110× |
| [E128 Muon](pum128muonmx0wide.json) | 336,610 | 356,752 | 1.059× | 1.054× |

Each format reproduced its original 524 training metrics and five validation readouts exactly. Within these new pairs the two formats use the same faster router. The MXFP8 medians improved about 11% compared with the separate original processes, so crediting only NVFP4 with the new routing choice would exaggerate the precision benefit.

### Direct router comparison

Both arms used NVFP4 with current optimizer summaries in this additional paired run. The only change was the two router settings. The checks covered every training loss, accuracy and gradient norm, and exact weights, optimizer state, fresh summaries, RNG and validation metrics at all five readouts.

| Model | Median ms original → faster | Throughput improvement | Four-group range |
|---|---:|---:|---:|
| [E64 AdamW](pum64adamworiginal1.json) | 10.983 → 9.813 | **12.08%** | 11.91–13.88% |
| [E128 Muon](pum128muonoriginal0.json) | 25.545 → 22.952 | **11.33%** | 11.27–11.41% |

Use this router as a starting point for these two flat workloads in subsequent comparisons. It removes more time than the weight scan and benefits both precisions. The next performance question is how much H128 Muon can recover from grouped matrix operations and memory traffic. With the faster router, clipping and Muon alone took 12.69 ms of the 22.96 ms NVFP4 update on E128 in the phase study.

## Reproduction

Use local TinyStories training data at `training_data/tinystories-train-00000.byte_tokens.npy`. Run from the repository root with Torch 2.15.0+cu132 and CuTe DSL 4.9. Use a fresh directory for raw data. The report also runs with no argument to audit the archive alongside this document.

```bash
export PYTHONPATH="$PWD" OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
out=$(mktemp -d)
for gpu in 0 1; do
    export CUDA_VISIBLE_DEVICES=$gpu
    e=128
    rev=()
    opt_trace=muon
    if [[ $gpu == 1 ]]; then e=64; rev=(--reverse); opt_trace=adamw; fi
    for opt in adamw muon; do
        for control in rescan mx; do
            flags=()
            if [[ $control == mx ]]; then flags=(--profile); fi
            python -m benchmarks.compare_situ_published_model "$out/pum$e$opt$control$gpu.json" --control "$control" --opt "$opt" --experts "$e" "${rev[@]}" "${flags[@]}"
        done
    done
    base="$out/pum$e${opt_trace}mx$gpu"
    python -m benchmarks.compare_situ_published_model "${base}wide.json" --control mx --opt "$opt_trace" --experts "$e" "${rev[@]}" --profile --wide "$base.json"
    python -m benchmarks.compare_situ_published_model "$out/pum$e${opt_trace}original$gpu.json" --control original --opt "$opt_trace" --experts "$e" "${rev[@]}"
    nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$out/pmtrace$e" python -m benchmarks.profile_situ_published_model "$out/pum$e${opt_trace}mx$gpu.json"
done
python -m benchmarks.report_situ_model_trace "$out/trace.csv" "$out/pmtrace64.sqlite" "$out/pmtrace128.sqlite"
python -m benchmarks.report_situ_published_model "$out"
python -m pytest -q tests/test_situ_published_model.py tests/test_situ_published_grid.py
```
