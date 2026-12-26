# Balanced routing in the E32 decoder

**The MoE can use future bytes.** The decoder uses masked self-attention and shifted targets. Both precision paths flatten batch and sequence before the router call. Sinkhorn computes column normalization over all rows, and hard selection enforces equal expert loads over the same pool. For E32 top four the pool has 4,096 or 8,192 rows and each expert receives 512 or 1,024 slots. The E128 packed path uses the same flattening. This dependency also exists with separate pools per sequence if they span future positions.

## Perturbation check

At seed 731, the initialized MXFP8 model saw the first TinyStories training batch twice, then with byte 257 of the first sequence changed, then with its second half replaced by bytes from another window. First-layer router inputs matched exactly in the prefix and every other sequence. The identical replay reproduced every checked output. Counts below cover the first 256 positions of the edited sequence. Expert sets are sorted by ID to ignore slot order. Mixtures compare coefficients in that same order.

| Batch | Edit | Changed expert sets | Changed mixtures | Changed logit vectors | RMS logit change | Changed argmax |
|---|---|---:|---:|---:|---:|---:|
| [4K](prefixstats0.json) | One byte | 22 | 256 | 255 | 0.00311 | 0 |
| 4K | Second half | 31 | 256 | 256 | 0.00323 | 0 |
| [8K](prefixstats1.json) | One byte | 2 | 256 | 255 | 0.00280 | 0 |
| 8K | Second half | 33 | 256 | 256 | 0.00339 | 0 |

Changing one byte at 8K also changed expert sets at 65 positions in the other 15 sequences. The test establishes dependency. It does not quantify the effect on trained loss or attribute every downstream logit change solely to routing. A causal benchmark needs decisions and weights that can be reproduced from the available prefix, including when decoding with a cache. A token-local top-k reference with fixed expert biases and no capacity-driven reassignment is a useful control.

## Throughput for the original balancing policy

[Original decoder traces](decoder.csv) cover 12 post-warmup AdamW updates per arm per GPU. At 8K the median NVFP4 graph took 13.49 ms under Nsight Systems. Named routing kernels consumed 5.22 ms in aggregate, including 3.60 ms in Sinkhorn columns and 0.86 ms in quantile kernels. MXFP8 spent 5.21 ms in named routing kernels. Kernel sums can overlap and exclude surrounding Torch work. [Shared H512 kernel profiles](shared.csv) are separate isolated replays.

The follow-up sets warp_cached and native_warp_fused in both arms. All 524 records of loss, accuracy and gradient norm and five validation checks matched each precision's own original run for every row. The precision ratios are paired within each run. Comparisons across router schedules use separate runs. See the [original controls and sampling protocol](../README.md) and [timings](updates.csv).

| Optimizer and batch | MXFP8 → NVFP4 ms | MXFP8 → NVFP4 k tokens/s | Original precision ratio | Updated precision ratio |
|---|---:|---:|---:|---:|
| [AdamW 4K](stackmxadamwcached0.json) | 7.186 → 6.604 | 570 → 620 | 1.072× | 1.088× |
| [AdamW 8K](stackmxadamwcached1.json) | 10.294 → 9.141 | 796 → 896 | 1.090× | 1.125× |
| [Muon 4K](stackmxmuoncached0.json) | 10.462 → 9.790 | 392 → 418 | 1.057× | 1.068× |
| [Muon 8K](stackmxmuoncached1.json) | 13.364 → 12.178 | 613 → 673 | 1.074× | 1.094× |

## Reproduction

Use the parent environment and add `--cached-router` to each MXFP8 comparison command, retaining order and screen. Save the four outputs under the names above. Rebuild and verify with `python -m benchmarks.report_e32_router docs/nvfp4_goal/quant_prep/e32_decoder/stack/profile`. Run the prefix check with `CUDA_VISIBLE_DEVICES=1 python -m benchmarks.check_e32_prefix 1 /tmp/prefix8k.json`. Use device and board 0 for 4K. For each board, capture benchmarks.trace_e32_stack and benchmarks.profile_e32_shared under Nsight Systems with the CUDA profiler API capture range and CUDA graph node tracing. Export as steptrace0.sqlite and shprof0.sqlite, using suffix 1 for board 1. Run `python -m benchmarks.report_e32_traces TRACE_DIR OUT_DIR`.
