# Active width held at 512 across dense and routed SiTU

[Opt-in split-K for H512 dW](split_dw/README.md) accelerated backward by 6–15% in six compiled layer comparisons. E32 at 32K improved by 1.27% with AdamW and 0.43% with Muon plus AdamW. Reordered reductions changed the training histories.

At 32,768 tokens, moving from 32 to 128 experts gave a small relative backward gain, a larger relative forward loss and a slightly lower overall NVFP4 speedup on both widths. Both precision paths took longer with 128 experts. The larger difference was between dense and routed backward.

| Width | Active path | F | B | F+B | MXFP8 ms | NVFP4 ms |
|---|---|---:|---:|---:|---:|---:|
| D512 | Dense H512 | 1.551× | 1.156× | 1.256× | 0.712 | 0.564 |
| D512 | E32 × H128 top 4 | 1.306× | 1.484× | 1.426× | 1.463 | 1.026 |
| D512 | E128 × H128 top 4 | 1.217× | 1.518× | 1.412× | 1.587 | 1.124 |
| D768 | Dense H512 | 1.527× | 1.190× | 1.272× | 0.951 | 0.746 |
| D768 | E32 × H128 top 4 | 1.238× | 1.492× | 1.404× | 2.128 | 1.516 |
| D768 | E128 × H128 top 4 | 1.161× | 1.527× | 1.390× | 2.294 | 1.651 |

**How to interpret it.** D512 dense down dW with 64×64 output tiles has 64 independent tiles reducing across 32,768 positions. The grouped 128×128 alternative has 128 tiles reducing across 4,096 positions at E32, then 512 reducing across 1,024 at E128. Gate/up has twice the tile counts. Wider grids can alleviate underutilization on small output matrices. Packing more weights per token can work in the opposite direction for forward. These are mechanisms consistent with the results. The runs measure entire layers and do not attribute the difference to an individual kernel via counters.

Input, upstream gradient, active GEMM FLOPs and activation width are fixed within a board. E32 and E128 use the same balanced permutations and route probabilities regrouped into different expert counts. The routed measurements include combine and route gradients with supplied assignments. They exclude the router and optimizer. Each path uses fresh weight packing. For dense, the table uses the [shared H512 schedule](../masked_e32/jointdw1.json) transferred from 8K. With the original generic dense schedule, forward plus backward was 0.987× and 1.092× respectively. This is a fixed schedule comparison. The [broader scorecard](../overview.md) includes wider dense shapes.

## Reproduce

Use the [study environment](../masked_e32/protocol.md). Each width runs on one HOME 5090. Each pair uses fullgraph compilation, CUDA graph replay, a fresh forward before each backward, 12 replays per sample and four groups separated by four seconds. GPU 0 uses ABBABAAB, BAABABBA, BAABABBA and ABBABAAB. GPU 1 complements the order. Each output and gradient passes the study cosine and relative L2 screen against FP32. The timings are pooled medians. Speed uses the reciprocal median of the four candidate to baseline group time ratios.

```bash
for i in 0 1; do
  width=$((512 + 256*i))
  CUDA_VISIBLE_DEVICES=$i python -m benchmarks.compare_situ_sparsity "$width" "/tmp/widthfix$i.json"
  CUDA_VISIBLE_DEVICES=$i python -m benchmarks.compare_situ_sparsity "$width" "/tmp/widthdense$i.json" --dense-transfer
done
```

[GPU 0](widthfix0.json) · [GPU 1](widthfix1.json) · [Dense transfer D512](widthdense0.json) · [Dense transfer D768](widthdense1.json)
