# Directional NVFP4 on the fused E128 trainer

All 16 paired wall-clock groups against full MXFP8 cleared 1.30×. The weakest group reached 1.30738×. The cost of switching from one scale per 16×16 square to independent 1×16 row and column fits was within 1% on the single seed tested for that comparison. Both formats use the same fused router, residual and shared expert reductions. These results use current bank maxima. The [delayed optimizer writer](../writeback/README.md) is a separate experiment.

| Optimizer | Seed | Control | GPU ratio | Wall ratio | Control targets/s | Directional targets/s |
|---|---:|---|---:|---:|---:|---:|
| AdamW | 711 | Square NVFP4 | 0.99866× | 0.99861× | 1,178,705 | 1,178,663 |
| Muon | 711 | Square NVFP4 | 1.00659× | 1.00722× | 1,089,100 | 1,096,329 |
| AdamW | 712 | MXFP8 | 1.35819× | 1.33623× | 881,343 | 1,177,187 |
| Muon | 712 | MXFP8 | 1.33430× | 1.31396× | 834,734 | 1,096,138 |
| AdamW | 713 | MXFP8 | 1.35891× | 1.33505× | 881,894 | 1,177,128 |
| Muon | 713 | MXFP8 | 1.33086× | 1.30936× | 834,712 | 1,092,718 |

Each ratio is the median of four group ratios of medians. Target rates use all timed wall windows. Each arm has 16 observations of 100 updates after 100 warm updates. Wall time includes 524,288 common MXFP8 evaluation targets and flushed local logging per observation. It excludes compilation, checkpointing, diagnostic native scoring and the four-second inter-group gaps. [Timing data](timing.csv) includes every group ratio and p50, p95 and p99 of window averages.

The four-layer width-768 decoder uses BF16 attention, 128 routed H128 experts per layer, top 4 and a shared H512 expert. Each update has 64 × 512 targets. The MXFP8 control uses MXFP8 for all six routed GEMMs. Across six pairs, every training record through step 3000 and every native validation result matched the previous trajectories exactly (36,000 training records and 360 validations). This verifies the fusion on the same data and seeds. The [learning conclusions](../README.md), including the remaining Muon gap at matched tokens, still apply.

## Reproduction

Use the [same environment, physical devices and data](../method.md) and the [paired protocol](protocol.md). The [report](../../../../benchmarks/report_live_situ_directional.py) checks source and control signatures, graph rewrite counts, timing attribution and training histories.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
for seed in 711 712 713; do
    CUDA_VISIBLE_DEVICES=0 python -m benchmarks.live_situ_directional adamw "$seed" "$out/adamw$seed.json" &
    adam=$!
    CUDA_VISIBLE_DEVICES=1 python -m benchmarks.live_situ_directional muon "$seed" "$out/muon$seed.json" &
    muon=$!
    wait "$adam" && wait "$muon" || exit 1
done
CUDA_VISIBLE_DEVICES='' python -m benchmarks.report_live_situ_directional "$out"
```
