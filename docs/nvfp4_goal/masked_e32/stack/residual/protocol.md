# E32 reduction experiments

Use the [concurrent E32 setup](../concurrent/protocol.md). GPU 0 runs AdamW and GPU 1 runs Muon plus AdamW. This is the same six-layer, bidirectional D512 masked-byte model with per-sample Sinkhorn, pooled assignment, top-four H128 routed experts and one H512 shared SiTU. QK RMSNorm, FP32 rotary tables, BF16 attention and stochastic rounding remain fixed. Each arm uses seed 741. Timing includes all optimizer work, clipping and readback.

## What is fused

In the compiled graph each token has four BF16 routed vectors of width 512. Multiply them by the corresponding FP32 routing weights and accumulate in their original order. Add the BF16 shared branch in FP32, add the residual in FP32, then write BF16. Torch 2.15 keeps this intermediate sum in registers across the first cast and rounds before RMSNorm in this training graph. A standalone expression can lower differently. These post-grad rewrites target this exact graph and are restricted to the experiment.

The baseline materializes 8,192 × 512 FP32 values per block. Consuming that output locally removes one 16 MiB write and a matching read per block, or 192 MiB per six-block forward. This is logical buffer traffic. It does not predict HBM traffic or net savings because the remaining normalized outputs, residual and saved statistics must still be produced.

The first screen compares the vector width, lane group size and threads per block in [the residual pass](../../../../../benchmarks/e32_residual.py). The second screen reverses the setup order, repeats the four-value vector and measures [a CuTe kernel](../../../../../rtx/kernels/rms_residual.py) that also computes the next normalized activation and saves the FP32 inverse RMS for backward. One warp handles one token with two vectors of eight values per lane. Even and odd square sums use the compiled graph's reduction order before the warp tree. The dropout-free residual path still writes the rounded sum for the next skip connection.

The [replay test](../../../../../tests/test_e32_residual.py) forces the observed BF16 boundary before the compiled reference norm. For every schedule, it changes the slot order and input magnitude during CUDA graph replay and checks the residual, plus normalized activations and inverse RMS when applicable. The end-to-end test checks each precision against its own recorded history of loss, gradient norm and accuracy. All variants must agree with the corresponding live control on validation, RNG and optimizer state after the 12 warmup updates and each of four timing groups. Each group includes four 32-update windows per arm, with four seconds between groups. The paired speed ratio uses the median of per-group relative latencies. Phase latencies are medians of the last replay in each window. Reported allocation peaks are incremental during setup and can vary with graph order.

## Reproduction

Run the GPU commands once per idle board with the board index in i and a fresh directory in b, following the linked environment setup. Place results beside a copy of the [product controls](../products/README.md) for verification.

```bash
export CUDA_VISIBLE_DEVICES="$i"
python -P -m pytest -q tests/test_e32_residual.py
python -P -m benchmarks.e32_residual "$i" "$b/eskip$i.json" v4 v8 small wide
python -P -m benchmarks.e32_residual "$i" "$b/efold$i.json" v4 norm2 norm4 norm8 --reverse
python -P -m benchmarks.e32_residual "$i" "$b/ematch$i.json" v4 norm2 --matched
python -P -m benchmarks.report_e32_residual "$b"
```

The final comparison gives MXFP8 the same post-grad pass through [the existing saved expert slot interface](../../../../../benchmarks/situ_mx_output.py). The MXFP8 GEMMs and backward stay unchanged. Its forward exposes the saved BF16 per-expert output before the original FP32 token reduction. Both formats can now call the same CuTe reduction. Each graph also checks that exactly six sites were rewritten. The names v4 and norm2 respectively denote the residual-only 4-value vector schedule and the full reduction with two warps per block. These were selected from the initial screens as a single common pair of schedules across boards. Only the matched runs count toward the [main scorecard](../../../bidi_targets.csv).

In updates.csv, vs_control compares each arm to its own precision's unfused control. The reference column indicates the MXFP8 arm for each speed comparison. The first two screens have only one MXFP8 control. In the final screen fused NVFP4 is compared to the corresponding fused MXFP8 control. Each JSON includes the 16 individual timing windows per arm, history and five validation checks.
