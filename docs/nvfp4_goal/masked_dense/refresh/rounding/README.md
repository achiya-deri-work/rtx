# Generating stochastic scale samples inside dense backward

**D512 AdamW sits on the 1.30× line.** At 8,192 positions the five-arm screen reached 1.29983× MXFP8. Reversing the order and retesting the combined change reached 1.30028×. Four of eight paired groups cleared 1.30×. Keep the target open.

## What changed

The [Torch 2.15 pass](../../../../../rtx/experimental_dense_inductor.py) reuses the Inductor seed vector for the backward graph. For the four SiTU scales it keeps the first 512 uniforms for signs and regenerates the scale samples inside the two partner packs. The down operands use the second and first scale slices, in that order. Gate/up uses the third and fourth. For QKV and O the scale packer starts at counter 256 and consumes two successive equal grids. The counter follows the logical gradient index before the scale layout permutation. This handles both BF16 sources packed in backward and columns packed in forward.

The combined change eliminates 120 MiB of logical FP32 random arrays per D512 update and 320 MiB at D1024, plus 2 KiB of reserved projection draws per layer. Storage reuse and fusion mean the numbers cannot be interpreted as measured DRAM traffic or as savings in peak allocated memory. Each D512 layer has one joined SiTU and two projection sites. The pass recognized all 18 sites at D512 and all 24 at D1024.

## Full dense updates

The control is the [evict-first schedule](../evict/README.md) on both widths. All NVFP4 arms use that same schedule. Times are medians of 16 windows in milliseconds. Relative throughput uses four paired groups. The update includes the model, gradient clipping, metrics and optimizer. The first two rows separate generating scales inside just SiTU, just the projections, or both. The confirmation changes the launch order and keeps compiler graph caching disabled for every arm.

| Recipe | MXFP8 | NVFP4 control | SiTU only | QKV and O only | Both | Both vs control | Both vs MXFP8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [D512 AdamW](rnd512_0.json) | 6.453 | 4.993 | 4.991 | 5.002 | 4.960 | 1.0054× | 1.29983× |
| [D1024 Muon](rnd1024_1.json) | 32.018 | 25.466 | 25.379 | 25.376 | 25.258 | 1.0086× | 1.26808× |
| [D512 AdamW confirmation](cfrnd512_0.json) | 6.454 | 5.034 | — | — | 4.964 | 1.0143× | 1.30028× |
| [D512 Muon](cfrnd512_1.json) | 8.136 | 6.758 | — | — | 6.688 | 1.0099× | 1.21643× |

At D512, switching just the projection packers regressed slightly. The combined change won all 16 dense timing groups. A two-way comparison between the original and combined schedule is the strongest simple choice for these workloads. Revisit separate tuning if a single-family option wins on another workload. The remaining gap to 1.30× is roughly 0.43 ms at D512 Muon and 0.63 ms at D1024 Muon. The optimizer alone takes about 13.06 ms of the 25.26 ms D1024 NVFP4 update. It also costs about 13.14 ms with MXFP8.

## E32 at 8K

Both precision arms retain [the optimized E32 stack](../../../masked_e32/stack/README.md), including per-sample Sinkhorn, pooled QB and repair, the ordered embedding and batched Muon where applicable. The NVFP4 control already generates the routed expert rounding samples in its registered backward. The two added arms first enable the eviction hint for the shared H512 expert and then generate its scale samples and those of the two attention projections in the packers. The extra pass covers 84 MiB of logical arrays plus 12 KiB of reserved draws.

| Optimizer | MXFP8 ms | Prior NVFP4 ms | Hint ms | Hint and inline ms | Combined vs prior | Combined vs MXFP8 |
|---|---:|---:|---:|---:|---:|---:|
| [AdamW](e32rnd0.json) | 10.239 | 8.927 | 8.900 | 8.860 | 1.0078× | 1.1541× |
| [Muon](e32rnd1.json) | 11.826 | 10.695 | 10.690 | 10.663 | 1.0028× | 1.1068× |

Keep these E32 options experimental. The combined arm lost the first group against the prior NVFP4 control by 1.61% on AdamW and 0.26% on Muon. It won the other three groups on each. This is a small and inconsistent gain. Even using these medians, another 0.98 ms on AdamW and 1.57 ms on Muon would be needed for 1.30×.

All 24 arms across the six comparisons matched their archived 524-step training histories and all five validation readings. Within each comparison NVFP4 parameter and optimizer tensors and RNG states matched at steps 12, 140, 268, 396 and 524. These checks establish exact replay for one seed. They leave the [precision gap](../../../masked_penalty.md) unchanged.

## Using the pass

For a static SM120 training graph on Torch 2.15 with the experimental SiTU and direct projection operators, pass a local option to the outer compiler. Use a dense RHT16 schedule with a joint partner tile for SiTU. The pass also works on direct projections without SiTU. The two flags can be set independently. Inductor owns the seed tensor and the runtime receives it as an ordinary input. No extra generator or global compiler setting is required.

```python
from rtx.experimental_dense_inductor import DenseScaleRounding

rounding = DenseScaleRounding(situ=True, projections=True)
compiled = torch.compile(
    model,
    fullgraph=True,
    dynamic=False,
    options={"post_grad_custom_pre_pass": rounding},
)
```

The matcher requires the Torch 2.15 random lowering, a single-use seed lookup, a uniform FP32 draw and the original split or tail layout. Incompatible sites stay unchanged. Counts record newly compiled sites and can be zero on cache hits. Leave the pass disabled when using another graph transformation unless the two are explicitly composed and verified. No model or tuner defaults change.

## Verification and reproduction

[Tests](../../../../../tests/test_dense_scale_rounding.py) cover unsupported patterns, both projection save modes, changed inputs, zero rows, RNG advancement, draws before and after rounding and exact outputs and gradients on CUDA graph replay. The complete-update checks use seed 741, 12 warmup updates and 16 windows of 32 steps per arm. Each pair sees ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps, or the reverse mapping. D512 AdamW confirmation swaps the order from the screen. The model comparisons keep RMS prenorm, QK RMSNorm, FP32 rotary tables, BF16 bidirectional attention and both optimizer recipes fixed.

[Measurements](updates.csv) give p50, p95 and p99 of window averages. Phase events sample the final step in each window. Memory is the incremental resident allocation and peak during setup of each arm. The order affects allocator reuse. These values cannot predict standalone peak VRAM.

Use the [parent environment](../../protocol.md) and a fresh directory `b`. Run commands for the same card sequentially. To audit an existing result directory use the report command alone.

```bash
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.compare_dense_evict 512 adamw "$b/rnd512_0.json" --rounding
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.compare_dense_evict 1024 muon "$b/rnd1024_1.json" --rounding
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.compare_dense_evict 512 adamw "$b/cfrnd512_0.json" --confirm
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.compare_dense_evict 512 muon "$b/cfrnd512_1.json" --confirm
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.compare_masked_e32_updates 0 "$b/e32rnd0.json" --rounding
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.compare_masked_e32_updates 1 "$b/e32rnd1.json" --rounding --grouped
python -P -m benchmarks.report_dense_rounding --root "$b"
```
