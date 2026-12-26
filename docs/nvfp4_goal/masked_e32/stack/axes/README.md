# E32 projection backward at 8K tokens

[Kernel schedule screen](screen.csv) · [Matched training updates](updates.csv) · [Residual controls](../residual/README.md) · [E32 and E128 phase tables](../../../bidi_phases/index.html)

## Complete updates

Adding inverse RoPE and QK RMSNorm backward to the QKV gradient packer improved all eight paired groups against the live NVFP4 residual control. The zero-aware reciprocal by itself lost seven of eight groups. Combining it with rotary changed the result in opposite directions on the two boards. Keep the simpler one-tile rotary fusion as a benchmark candidate. Public defaults are unchanged.

| Optimizer | Schedule | Backward ms | Update ms | Speed vs MXFP8 | Gain vs NVFP4 control |
|---|---|---:|---:|---:|---:|
| [AdamW](eax0.json) | MXFP8 | 5.130 | 9.649 | 1.0000× | |
| | NVFP4 control | 3.914 | 8.047 | 1.1996× | |
| | Zero-aware | 3.919 | 8.054 | 1.1987× | −0.07% |
| | Rotary | 3.903 | 8.028 | 1.2024× | +0.24% |
| | Rotary and zero-aware O | 3.906 | 8.031 | 1.2011× | +0.17% |
| [Muon plus AdamW](eax1.json) | MXFP8 | 5.018 | 11.281 | 1.0000× | |
| | NVFP4 control | 3.791 | 9.752 | 1.1589× | |
| | Zero-aware | 3.798 | 9.764 | 1.1578× | −0.08% |
| | Rotary | 3.783 | 9.728 | 1.1615× | +0.22% |
| | Rotary and zero-aware O | 3.783 | 9.725 | 1.1621× | +0.27% |

All rows use the v4 residual fusion, shared branch overlap, pooled assignment and per-sample Sinkhorn. Each precision has a separate control. The zero-aware arm changes both O and QKV. Rotary replaces the QKV packer entirely, leaving the zero-aware change on O alone in the combined arm. Time columns are medians of 16 windows of 32 updates. Ratios pair medians within each of four interleaved groups. Rotary would need another 309 µs for AdamW and 704 µs for Muon to reach 1.25×. This is seed 741 only.

All seven arms per board reproduced 524 readings of their own format, including two additional controls without residual fusion. Validation, optimizer state and CUDA RNG agreed within each format at steps 12, 140, 268, 396 and 524. This does not close the loss gap between formats.

## Isolated screen

All ten buffers matched the baseline byte for byte on both HOME 5090s. The probe changes the scale of its inputs, inserts rows and channels of signed zeros, and changes the Philox seed. It replays six identical calls per graph on warm buffers, with 24 graph launches per sample and 16 interleaved samples per schedule. The reported microseconds are CUDA event time per call. These synthetic gradients do not establish sparsity in a training run.

The zero-aware variant retains the corrected reciprocal path for zero elements, including negative zero. The usual guard can send a whole warp through division. On synthetic gradients with every seventh row and every 31st channel set to zero this improved O packing by 1.24–1.25× and QKV packing by 1.40–1.43×. On dense QKV it regressed by 1.3–1.5%. The 16×128 transpose variants lost to the original 32×64 schedule. The other tile shapes, packed BF16 shared storage, refined reciprocal and native BF16 pair decode showed no consistent improvement.

## Reproduction

Use the [HOME setup](../concurrent/protocol.md) and a fresh output directory alongside the products directory. Run each GPU separately with its own visible device and board index i. GPU 0 uses AdamW and GPU 1 uses Muon plus AdamW. Run the report after both finish.

```bash
flags=()
if [ "$i" = 1 ]; then flags+=(--reverse); fi
python -P -m benchmarks.probe_e32_axes "$out/axdeep$i.json" zero c32 c128 p32 p64 p128 rcp bf zero+bf "${flags[@]}"
python -P -m benchmarks.e32_residual "$i" "$out/eax$i.json" v4 --matched --axes zero rotary rotary+zero
python -P -m benchmarks.report_e32_axes "$out"
```
