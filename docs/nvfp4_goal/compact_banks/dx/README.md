# E32 SiTU input gradient reduction

**Keep the existing schedules.** Fusing the ordered dX reduction into gate/up dW at 8K improved backward by 0.24–0.34%. The unchanged forward calculation moved by a similar amount. At 4K a separate reduction stream improved the full pass on one GPU and regressed on the other. No group reached the 1.35× MXFP8 goal in either direction.

[Paired ratios, p50, p95 and p99](phases.csv) · [Schedule screen](screens.csv) · [Kernel trace](trace1.json) · [Graph allocations](prof1.json)

| Tokens | RTX 5090 | B vs current NVFP4 | F+B vs current NVFP4 | F vs MXFP8 | B vs MXFP8 | F+B vs MXFP8 |
|---:|---:|---:|---:|---:|---:|---:|
| 8192 | [0](tail0-0.json) | 1.0024× | 1.0031× | 1.236× | 1.274× | 1.260× |
| 8192 | [1](tail0-1.json) | 1.0034× | 1.0047× | 1.241× | 1.317× | 1.292× |
| 4096 | [0](tail5-0.json) | 1.0204× | 1.0141× | 1.146× | 1.045× | 1.082× |
| 4096 | [1](tail5-1.json) | 1.0001× | 0.9859× | 1.107× | 1.027× | 1.056× |

These are [complete routed expert measurements](../README.md) at D512, H128 and top four with shuffled balanced assignments. The router, shared branch and optimizer are excluded. Both NVFP4 arms use current scale estimates, parallel dY at 8K and compact CTA scanning at 4K. Each record retains the input plan in `nv`, the actual shared settings in `effective_nv` and the candidate schedule in `tail`. Both comparisons use four interleaved groups of eight observations, four-second gaps and reversed labels on GPU 1. Each observation contains 24 forward and backward replays. Each NVFP4 schedule reproduced output, four gradients and CUDA generator state byte for byte with changed inputs, zero rows, new weights and shuffled assignments.

## Cost of the removed launch

The [fused kernel](../../../../benchmarks/situ_dx_warps.py) uses three spare producer warps per CTA. Each warp loads four tokens' route indices together and processes two tokens per loop iteration after unrolling. Each lane loads 16 BF16 channels per route, adds the four contributions in their original FP32 order and rounds once. The [separate version](../../../../benchmarks/situ_dx_tail.py) at 4K uses one token per warp and eight warps per CTA, with dW on a second stream.

On GPU 1 the median 8K reduction took 6.656 µs over 12 traced replays. Moving it into dW raised that GEMM from 9.072 to 14.000 µs, consuming about 74% of the removed launch. dX still writes 32 MiB of BF16 slot gradients that must be reread. Backward went from 20 to 19 launches and 135.824 to 133.392 µs in the trace. The unprofiled paired measurements above determine the decision. Both graph pairs retained 37,880,832 bytes and showed zero allocation growth over 32 warm replays.

The selection screens used 14 randomized samples of 24 replays after four warmup rounds. We screened 76 separate schedules at 8K on [GPU 0](screen0-0.json) and [GPU 1](screen0-1.json), plus 12 fused schedules on [GPU 0](warps0-0.json) and [GPU 1](warps0-1.json). GPU 0 screened [24 batched lookups](lookup0-0.json) at 8K. At 4K GPU 0 ran the [separate](screen5-0.json) screen and GPU 1 ran the [fused](warps5-1.json) screen. Negative vector widths request early L2 eviction. The two digits after `b` give the number of route groups loaded together and the loop unroll factor.

## Reproduce

Use the [parent environment](../README.md). The commands below run each GPU in turn.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
for card in 0 1; do
    export CUDA_VISIBLE_DEVICES=$card
    reverse=()
    if ((card)); then reverse=(--reverse); fi
    python -m benchmarks.probe_situ_dx_tail "$out/screen0-$card.json" 0
    python -m benchmarks.probe_situ_dx_tail "$out/warps0-$card.json" 0 --fused
    python -m benchmarks.compare_situ_compact_banks "$out" 0 5 --variant tail "${reverse[@]}"
done
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.probe_situ_dx_tail "$out/lookup0-0.json" 0 --batch
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.probe_situ_dx_tail "$out/screen5-0.json" 5
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.probe_situ_dx_tail "$out/warps5-1.json" 5 --fused
CUDA_VISIBLE_DEVICES=1 nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$out/prof1" python -m benchmarks.profile_situ_compact_banks "$out/prof1.json" 0 --tail-study
python -m benchmarks.report_situ_mx "$out/prof1.sqlite" "$out/trace1.json"
python -m benchmarks.report_situ_dx_tail "$out"
```
