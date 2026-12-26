# E32 bidirectional profile before the routing scope change

These 8K runs use the original **global Sinkhorn, global QB and repair** over 16 × 512 input tokens. The two precision arms share BF16 bidirectional attention, FP32 router and optimizer policy within each card. Only projections and shared and routed expert GEMMs switch precision. [Parent protocol](../protocol.md) covers inputs and kernel schedules.

## Where time goes

[Per-update trace](timings.csv) · [Kernel totals](kernels.csv) · [Capture](../../../../benchmarks/trace_e32_stack.py) · [Analysis](../../../../benchmarks/report_masked_profile.py)

The first 24 updates reproduced the original seed-741 training history exactly. Nsight Systems 2025.6.3 traced CUDA graph nodes on steps 13–24. The table gives median milliseconds. Overlapping intervals are split equally among active kernels. Gaps contain no traced graph kernels. The optimizer estimate begins at the first gradient norm reduction after the tied embedding gradient. Router time counts kernels named for routing and excludes affinity GEMMs and general Torch operations. Other includes projection and expert work, loss, norms and unattributed Torch kernels. The separate kernel totals file reports summed durations, which can overlap. Profiling times include instrumentation overhead.

| GPU and recipe | Graph | Optimizer | SDPA | Named router | Embedding dW | RoPE | Other | Gaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 AdamW MX | 10.784 | 1.371 | 1.242 | 1.213 | 0.392 | 0.207 | 5.672 | 0.683 |
| 0 AdamW NV | 9.624 | 1.374 | 1.241 | 1.246 | 0.391 | 0.214 | 4.444 | 0.735 |
| 1 Muon MX | 13.486 | 4.007 | 1.195 | 1.156 | 0.379 | 0.201 | 5.491 | 1.059 |
| 1 Muon NV | 12.330 | 4.006 | 1.193 | 1.171 | 0.381 | 0.211 | 4.281 | 1.096 |

## Complete update ablations

On each 5090 two resident compiled graphs started from identical weights, inputs and optimizer states. After 12 warmups each sample ran 32 consecutive full updates including metric readback. Four groups followed ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps. The paired speed uses the reciprocal median of the four B/A group ratios. All training histories matched the archived precision through step 524. Optimizer tensors, RNG and validation matched the control at steps 12 and 524.

| Change | Optimizer and format | Median ms/update A → B | Paired gain | Groups faster |
|---|---|---:|---:|---:|
| [Shared H512 dW](bidishared0.json) | AdamW NV | 9.525 → 9.406 | 1.27% | 4/4 |
| [Shared H512 dW](bidishared1.json) | Muon NV | 12.380 → 12.282 | 0.70% | 4/4 |
| [Ordered embedding](bidifloat0.json) | AdamW NV | 9.537 → 9.126 | 4.46% | 4/4 |
| [Ordered embedding](bidifloat1.json) | Muon MX | 13.453 → 13.101 | 2.70% | 4/4 |

The shared change reuses the 8K dual 64×64 dW tiles and 64×64×256 joint preparation from the isolated study. Both whole-step effects are below the 2% screening threshold. The embedding gradient uses a stable ID sort and ordered FP32 sum for all 258 embedding rows, including 1,232 mask positions. Passing a BF16 producer directly changed both warmup histories and was rejected. The final variant preserves the FP32 boundary. Both changes are opt-in with separate flags. These gains cannot be added or attributed to a precision switch. No public defaults changed.

## Reproduction

Use the parent environment and set the repository and the GPU benchmarking skill's scripts directory on PYTHONPATH for the paired helper. Use fresh output directories. The benchmark supplies the original batch scope explicitly.

```sh
export PYTHONPATH="$PWD:$HOME/.codex/skills/gpu-benchmarking/scripts"
for i in 0 1; do
    export CUDA_VISIBLE_DEVICES=$i
    nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite -o "$out/bidiupdates$i" python -P -m benchmarks.trace_e32_stack "$i" --masked
    python -P -m benchmarks.compare_masked_shared "$i" "$out/bidishared$i.json"
    prec=publish
    if (( i )); then prec=mx; fi
    python -P -m benchmarks.compare_masked_shared "$i" "$out/bidifloat$i.json" --lookup "$prec"
done
python -P -m benchmarks.report_masked_profile "$out" "$out"
```
