# D512 full updates with ordered embedding and fused QKV backward

The [native CUDA rounding comparison](native/README.md) clears all nine selected D512 layer cases at 8K, 16K and 32K. Full Muon updates reach 1.221×, 1.313× and 1.347× MXFP8. At 8K, work after backward takes 36% of NVFP4 update time. E32 dynamic experts remain below the phase targets on both 5090s.

[Longer Muon and AdamW training](learning/README.md) · [32K QKV schedules](stripes/README.md) · [Timings and warm peaks](steps.csv) · [Ordered only](ordered/lt/) · [Both changes](rotary/lt/) · [Earlier SiTU panels](../adjoint/README.md) · [Individual layer goals](../directions.md)

Full updates on the 16-block decoder pass 1.30× over genuine MXFP8 in all four timing groups at 16K and 32K. Keep the separate QKV backward at 8K. Neither option reaches the target there. The results are experimental.

| Targets | Ordered only NV ms | Fused NV ms | Faster path MX ms | NV targets/s | Speed | Worst group |
|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | **16.120** | 16.258 | 19.593 | 508,180 | 1.216× | 1.214× |
| 16,384 | 25.532 | **24.963** | 32.658 | 656,337 | 1.308× | 1.304× |
| 32,768 | 49.701 | **47.877** | 63.460 | 684,427 | 1.325× | 1.325× |

Both formats use the same ordered byte embedding gradient. Stable sorting preserves FP32 summation order for repeated IDs. Both retain tied BF16 weights, QK normalization, FP32 rotary tables, 512-token causal BF16 attention and the previous tuned model and optimizer recipe. Only NVFP4 uses the new rotary packing. Select by complete update time. The two variants were timed in separate processes with MXFP8 interleaved inside each. The 16K Muon head solver changed from the earlier panel study but was identical across both new runs and formats.

## What moves

The [compiled backward views](trace/views.csv) show all 48 layer invocations across the three fused runs. For each FlashAttention backward result, Inductor feeds its three buffers to the packer using zero-offset reinterpretations. The head and sequence strides swap from 64 and 512 to 512 and 64. The contiguous guards require no copy for these layouts.

The [CuTe packer](../../../../../../../../benchmarks/d512_rotary.py) computes inverse RoPE and QK norm backward in FP32 with the original BF16 rounding points, then reads the same shared tile in two directions. V uses a separate kernel. Input and weight gradients reduce over different axes. Each needs its own 16-element groups of NVFP4 codes and scales. Both packed buffers are real. This removes the combined BF16 gradient intermediate of 96 MiB per layer at 32K and its subsequent read. That is logical traffic, not a measured DRAM saving. The input for the weight gradient still needs a separate token-axis RMSNorm reconstruction and packing kernel.

[Selected kernel durations](trace/kernels.csv) come from a single profiled NV update before either change on [GPU 1 at 16K](trace/d512-m16-1.json) and [GPU 0 at 32K](trace/d512-m32-0.json). At 32K the embedding gradient took 2.196 ms, inverse rotary and QK normalization took 3.062 ms, and the associated dual encoding took 1.633 ms across 16 blocks. The separate input reconstruction took 0.450 ms. Kernel durations may overlap. Reported speedups use unprofiled runs.

## Reproduction

Use the [existing environment and interleaving](../directions.md#reproduction), with the same CUDA visibility and case names. Run each command with a fresh output path. The audit reads the archived results.

```bash
CUDA_VISIBLE_DEVICES=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m benchmarks.train_d512_ordered d512-m16-1 /tmp/ordered16.json
CUDA_VISIBLE_DEVICES=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m benchmarks.train_d512_rotary d512-m16-1 /tmp/rotary16.json
python -m benchmarks.report_d512_update
python -m pytest -q tests/test_d512_update.py
```

Each arm reproduces its own prior 53 scores, initial weights, final model and optimizer digest and RNG digest. Five setup updates precede 16 timed samples of three fresh updates per format. Compilation and tuning are excluded. This check establishes short replay equivalence. It does not measure convergence or include a routed expert bank.
