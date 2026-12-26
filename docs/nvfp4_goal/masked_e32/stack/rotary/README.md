# QKV gradient packing in the E32 encoder

The smallest tile won all eight paired wall-time groups and all eight CUDA event groups over the [current NVFP4 control](../repair/README.md). The gain was small. Complete updates reached **1.159× MXFP8 with AdamW and 1.118× with Muon**. At the measured MXFP8 medians, reaching 1.30× would require saving another 0.93 ms and 1.47 ms respectively.

| Optimizer | Backward preparation | Update ms | Backward ms | Gain over separate NVFP4 | Groups won | Speed vs MXFP8 |
|---|---|---:|---:|---:|---:|---:|
| AdamW | MXFP8 | 10.102 | 5.271 | | | 1.000× |
| AdamW | NVFP4 separate | 8.734 | 4.264 | | | 1.155× |
| AdamW | NVFP4 1 tile | 8.704 | 4.247 | +0.33% | 4/4 | 1.159× |
| AdamW | NVFP4 2 tiles | 8.709 | 4.249 | +0.29% | 4/4 | 1.158× |
| AdamW | NVFP4 4 tiles | 8.731 | 4.266 | +0.05% | 4/4 | 1.156× |
| Muon + AdamW | MXFP8 | 11.681 | 5.144 | | | 1.000× |
| Muon + AdamW | NVFP4 separate | 10.475 | 4.137 | | | 1.115× |
| Muon + AdamW | NVFP4 1 tile | 10.454 | 4.116 | +0.23% | 4/4 | 1.118× |
| Muon + AdamW | NVFP4 2 tiles | 10.469 | 4.131 | +0.05% | 3/4 | 1.116× |
| Muon + AdamW | NVFP4 4 tiles | 10.495 | 4.147 | −0.27% | 0/4 | 1.112× |

The QK kernel uses 128, 256 or 512 threads per block. The [study](../../../../../benchmarks/e32_rotary.py) reuses the [inverse rotary kernel](../../../../../benchmarks/d512_rotary.py) at eight D64 heads. It computes QK RMSNorm derivatives and packs both MS-EDEN orientations. A separate kernel packs V. This eliminates writing and reading a 24 MiB BF16 QKV gradient per layer, or 288 MiB of logical traffic per six-block update. Cache hits affect how much of this reaches DRAM. The reduction over scale peaks and seeded rounding remain. The QK affine gradient retains its eight-row partials. The packer keeps the original Philox seed index, reserved 256 draws and separate dX and dW offsets.

The three candidates reproduced all 524 training readings and all five validation scores for each optimizer on seed 741. FP32 optimizer state and CUDA random state matched the separate NVFP4 path at steps 12, 140, 268, 396 and 524. Both MXFP8 controls also matched their own archives. This leaves the [observed training loss gap](../../../gradient_diagnosis.md) unchanged. Incremental peak allocation differed by at most 1 MiB between one tile and separate NVFP4. Setup order and allocator reuse affect these measurements.

## Where the time went

Nsight Systems measured updates 13–24 in a separate process on each board. Both replays matched the training history and each pair had identical repair round counts. The [operand tests](../../../../../tests/test_e32_rotary.py) compared all packed outputs including both scale layouts and QK affine partials byte for byte against separate kernels. All three tile sizes passed on mixed and all-zero gradients on GPU 0.

| Optimizer | Preparation ms, separate → combined | QKV backward GEMMs ms | Entire QKV backward span ms |
|---|---:|---:|---:|
| AdamW | 0.3373 → 0.3195 | 0.1701 → 0.1697 | 0.5150 → 0.4969 |
| Muon + AdamW | 0.3337 → 0.3110 | 0.1646 → 0.1654 | 0.5058 → 0.4839 |

Preparation took 5.3% and 6.8% less GPU time. Both paths still launch 36 preparation kernels. The separate inverse rotary and two-orientation pack become one QK pack and one V pack. Inductor moved the two affine reductions past the GEMMs in each block. Both measurements include these reductions. The span runs from the end of the attention core backward through the last reduction or projection GEMM in each block. Active times divide overlap equally. Removing even the entire measured QKV backward span would leave both training recipes short of 1.30×.

## Scope and reproduction

[AdamW raw timings](rotstudy0.json) · [Muon raw timings](rotstudy1.json) · [Update, phase and memory measurements](updates.csv) · [Per-update traces](profile.csv)

Use the [training environment](../../protocol.md) with 16 sequences of length 512, per-sample Sinkhorn, pooled QB and repair, RMS prenorm, QK RMSNorm and bidirectional BF16 SDPA. The comparison changes the precision of the projections and both SiTU branches together against MXFP8. The paired NVFP4 comparison changes the QKV gradient producer alone. The [compiler pass](../../../../../benchmarks/e32_rotary.py) is scoped to this static Torch 2.15 study. Public defaults are unchanged.

Each of five arms trains through 12 warmup updates and 16 windows of 32 updates. Each pair follows ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps. Board 1 reverses the order. Wall times are medians of window means. CUDA event phase samples use the last update of each window. Ratios use the reciprocal of the median paired latency ratio across four groups. The best tile was selected on these timings. The small gain needs independent replication before generalizing.

Use an empty output directory for `b` and run each command on the matching board.

```bash
for i in 0 1; do
    export CUDA_VISIBLE_DEVICES="$i"
    python -P -m benchmarks.e32_rotary "$i" "$b/rotstudy$i.json"
    nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx \
        --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
        --export=sqlite -o "$b/rottrace$i" python -P -m benchmarks.e32_rotary \
        "$i" "$b/unused$i.json" --tiles 1 --trace
done
python -P -m pytest -q tests/test_e32_rotary.py
python -P -m benchmarks.report_e32_rotary --root "$b" --traces "$b" --out "$b"
```
