# QKV prenorm experiment

The [fullgraph experiment](../protocol.md) provides the workload, validation gates and frozen layer plans. Use the same device as each record. The cases are `d512-m8-1` on HOME GPU 1 and `d1024-m32-0` on GPU 0. Run from the repository root with the Torch 2.15 environment.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
export CUDA_VISIBLE_DEVICES=1
case_name=d512-m8-1
speed=docs/nvfp4_goal/tail/precision/batch/speed
python -m pytest -q tests/test_tail_prenorm.py
python -m benchmarks.profile_tail_prenorm "$speed/$case_name.json" "results/stage/$case_name.json"
python -m benchmarks.profile_tail_prenorm_model "$speed/$case_name.json" "results/model/$case_name.json"
```

## What survives until backward

For each row, save the FP32 inverse RMS, the residual input and references to the gain and weight. The residual is already needed by the block. The [forward kernel](../../../../../../../benchmarks/tail_prenorm.py) computes the normalized affine value in FP32, rounds to BF16 in registers and immediately packs the channel-axis operand. NVFP4 uses the existing fixed outer factors and 4/6 selection. MXFP8 uses native MMA128 E8M0 scales. Both retain the existing QK norm, FP32 rotary tables and BF16 attention.

The [backward pack](../../../../../../../benchmarks/tail_prenorm_dw.py) reconstructs each normalized value as
`bf16((float(x) * inv_rms) * float(gain))` before fitting independent token-axis scales. The quantized forward data cannot simply be reinterpreted as the token-axis layout. Reconstruction uses no division by gain and works with zero gains. For the norm adjoint, let `h = float(x) * inv_rms` and `v = float(dz) * float(gain)`. Then `dx = inv_rms * (v - h * mean(h * v))` and `dgain = sum_tokens(h * float(dz))`.

## Stage controls

The [stage driver](../../../../../../../benchmarks/profile_tail_prenorm.py) compiles five paths. All use the same frozen QKV schedule for each format.

- `original` uses the previous Inductor normalization and standard projection.
- `separate` uses the same warp reduction as the candidates with the standard projection. It isolates rounding differences.
- `dual` packs row data inside prenorm and also saves normalized BF16 for dW.
- `early` writes both low-precision orientations. A second forward kernel uses the residual and inverse RMS to pack the token axis. Both launches are in one custom op to pin that work to forward.
- `late` saves neither normalized BF16 nor the packed transpose. The token-axis reconstruction runs in the backward packing grid. D512 NVFP4 uses a separate backward transpose launch to reduce the work inside the scale rounding grid.

The two changed-input checks compare outputs, residual gradients, gain gradients, weight gradients and CUDA RNG with `separate` exactly. Report relative L2 separately against `original`. Time each of the three comparisons against `late` using 32 replays per sample and 16 samples per arm in four interleaved groups, with a four-second gap between groups. Repeat the comparisons independently. Stage measurements exclude the optimizer.

## Whole decoder

The [model driver](../../../../../../../benchmarks/profile_tail_prenorm_model.py) uses `late` on both precisions and changes only the QKV path. SiTU still gets BF16 from its own prenorm. Each arm runs five setup updates and 48 timed updates with the original batched Muon and FP32 masters. The full decoder, loss and accuracy use fullgraph compilation with AOT backward. A CUDA Graph also captures clipping and optimizer work. The driver checks the original schedules, initial weights, data and random stream, finite updates and the single-step eager gradient comparison. The old and new runs happened separately. Treat small timing changes between runs as directional. Only the MXFP8 versus NVFP4 ratios within each run are interleaved.
