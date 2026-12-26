# Fusing shared and routed input gradients in E128

[Fusing routed SiTU, the shared expert and the residual](output/README.md) saved 0.25–0.28 ms in forward per E128 update at 32K. Including validation and logging, NVFP4 reached 1.347× MXFP8 with AdamW and 1.312× with Muon. All eight groups cleared 1.30×. The pass matches the observed Torch 2.15 Inductor rounding order and stays experimental.

[Protocol](protocol.md) · [Wall times](timing.csv) · [Validation and host time](overhead.csv) · [Muon](live1.json) · [AdamW](live0.json) · [Original study](../README.md)

**Both optimizers passed 1.30× on the paired median including validation and local logging.** The first Muon group narrowly missed. The four-block D768 decoder uses 128 routed H128 experts with top four and an H512 shared expert. Each update processes 32,768 training targets. Both arms use causal BF16 attention and score the same 524,288 held-out targets in MXFP8 every 100 steps.

| Optimizer | GPU training | Through host readback | Original wall → fused wall | Fused wall ratios by group | Groups ≥ 1.30× |
|---|---:|---:|---:|---|---:|
| Muon | 1.32515× | 1.32511× | 1.29154× → 1.30281× | 1.29851, 1.30137, 1.30425, 1.30596 | 3/4 |
| AdamW | 1.35981× | 1.35976× | 1.32237× → 1.33460× | 1.32970, 1.33336, 1.33584, 1.33588 | 4/4 |

Wall time includes a flushed local log line. The remaining time outside GPU training and validation averaged 13–14 µs/update. Median validation was 203–206 ms per 100 updates. The [step boundary study](../../../../transfer/README.md) isolates the cost of the optimizer and the gaps between graph replays.

Each measurement uses 16 blocks per precision after 100 warmup updates, with four interleaved groups on the original HOME RTX 5090 per optimizer. The table reports the median of group speedups. Dividing by summed wall times gives 793k → 1,038k training targets/s for Muon and 844k → 1,134k for AdamW. We retained a 675 ms AdamW MXFP8 validation and a 4,217 ms Muon MXFP8 training block, both at update 200. These outliers increase the ratios of summed durations to 1.309× and 1.344× respectively for Muon and AdamW.

Each arm reproduced its seed 711 training history through update 1,700 and all original primary validation means. This repeats existing trajectories. It adds no independent convergence seeds. Data was GPU resident. Compilation, capture, checkpoints, network logging, inter-group pauses and diagnostic no-grad readouts are outside primary intervals.

## What changed

The [Nsight Systems trace summary](kernels.csv) covers 12 steady updates of each precision on the Muon card. Four separate BF16 additions of shared and routed expert input gradients took 334 µs per NVFP4 step and 301 µs on MXFP8. The benchmark now feeds the shared gradient to the NVFP4 panel reduction. It sums the routed gradients in FP32, rounds once to BF16 and adds the shared branch with the original rounding order. The router gradient still uses addmm. The MXFP8 schedule uses a different reduction and retains the separate add.

Removing four temporary 32,768 × 768 BF16 writes and reads avoids 384 MiB of logical traffic per update. Physical DRAM savings were not measured. Resident allocation changed by −0.5 MiB on Muon and +3.1 MiB on AdamW.

| NVFP4 optimizer | Backward ms before → after | Update ms before → after | Paired gain |
|---|---:|---:|---:|
| Muon | 13.012 → 12.777 | 29.863 → 29.615 | 0.86% |
| AdamW | 13.322 → 13.079 | 27.293 → 27.064 | 0.87% |

The [same-precision comparison](steps.csv) isolates the fusion. Each arm has 16 intervals of 32 updates after warmup, with phases sampled on the last update of each interval. Times are pooled medians. The gain uses the reciprocal median of the four fused-to-original time ratios. Every group improved. Parameters, optimizer state, RNG, training readings and validation matched at updates 12, 140, 268, 396 and 524.

## Reproduce

Run from the repository root with the original [environment and inputs](../../README.md). GPU 0 runs AdamW and GPU 1 runs Muon. The report verifies the archived device and source identities, schedules, histories and validation means. This is a benchmark-only graph rewrite for a specific producer, layout and shape. Public defaults are unchanged.

```sh
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
for i in 0 1; do
  export CUDA_VISIBLE_DEVICES="$i"
  opt=adamw
  if [ "$i" = 1 ]; then opt=muon; fi
  python -m benchmarks.compare_situ_shared_dx "$opt" "$out/joined$i.json"
  python -m benchmarks.live_situ_shared_dx "$opt" "$out/live$i.json"
done
python -m benchmarks.report_situ_shared_dx "$out"
CUDA_VISIBLE_DEVICES=1 nsys profile -c cudaProfilerApi --capture-range-end=stop \
  --cuda-graph-trace=node -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite \
  -o "$out/inline" python -m benchmarks.profile_situ_inline_loop muon
python -m benchmarks.report_situ_model_trace "$out/kernels.csv" "$out/inline.sqlite" --split-gemm
```

