# MXFP8 validation on the live NVFP4 model

The [paired wall-time comparison](paired/README.md) measures both training formats through identical MXFP8 validation and flushed logging.

[Protocol](protocol.md) · [All timings](timing.csv) · [Per-interval scores](intervals.csv) · [Muon log](muon.json) · [AdamW log](adamw.json) · [Three-seed comparison](../README.md)

**The same weights can serve both evaluation paths.** Each GPU reproduced all 3,000 training triplets, 30 original NVFP4 loss and accuracy pairs and the five late MXFP8 evaluation pairs from the independent transfer experiment. With one set of parameters and optimizer state, the alternate module structure took 4.1–4.2 ms to build and zero extra allocated CUDA tensor bytes at construction. The first MXFP8 validation including compilation took 8.85–9.12 seconds.

This is one repeated E128 run per optimizer on seed 711. It checks the path and the time spent between updates. Replaying the same training histories adds no independent samples of convergence.

## Measured training loop

Each of 29 intervals covers 100 training updates and a pass over 524,288 held-out targets in each format. The order alternates across intervals and is reversed between cards. The first 100 steps, graph setup and first validation calls precede these timings. GPU time includes input copies and metric clones. Training wall time also includes host readback once per 100 updates. Each loop prints one line per interval to a local log. Data resides on the GPU. Checkpoints, network logging and disk reads are outside this test.

| Optimizer | GPU ms/update | Wall ms/update before validation | Printing and loop total | NVFP4 validation mean | MXFP8 validation mean | Peak allocated |
|---|---:|---:|---:|---:|---:|---:|
| Muon | 29.716 | 29.720 | 1.77 ms | 164.71 ms | 204.99 ms | 7,692 MiB |
| AdamW | 27.075 | 27.079 | 1.85 ms | 159.88 ms | 201.78 ms | 8,378 MiB |

Host work outside the GPU training interval, including the print and loop residual, averaged under 4.8 µs per update on both GPUs. Validation itself was measurable. The combined peak includes the training graph, resident data and live evaluation activations. The zero allocation at view construction does not imply zero memory during evaluation.

| Optimizer | Training only | With NVFP4 validation | With MXFP8 validation | Measured loop with both |
|---|---:|---:|---:|---:|
| Muon | 1,102,554/s | 1,044,659/s | 1,031,412/s | 980,557/s |
| AdamW | 1,210,092/s | 1,142,629/s | 1,126,174/s | 1,067,494/s |

Each rate counts training targets only. The single-validation columns sum the measured training wall time with just the indicated evaluation, excluding the print and loop residual. Using MXFP8 instead of NVFP4 for validation every 100 updates added 1.28% to Muon wall time and 1.46% to AdamW wall time. Against training alone, the corresponding throughput costs were 6.45% and 6.93%. These measurements cover NVFP4 training only. They do not measure the complete wall-time ratio against MXFP8 training.

## How the weights are shared

The benchmark copies the Python module structure with every original parameter and buffer in the copy memo. It replaces the projection wrappers and changes the expert forward and attention schedule on this separate structure. The router and FP32 RoPE remain identical. Every named parameter must be the same object in both trees, including the tied head. The owner retains the NVFP4 maxima. The evaluation view has no optimizer and never writes weights. Treat this as a read-only benchmark helper. Loading into it, moving it, or changing parameters through it would also affect training.

The forward uses the original gradient-enabled compiled evaluation to match the earlier scores. Each minibatch contributes two detached scalars. No backward or optimizer update occurs during scoring. This implementation uses dynamic MXFP8 operands. The [prepacked inference measurements](../../../../../../../../../../../trained_inference/transfer/prefill/e128/README.md) use different checkpoints, router arithmetic and batch sizes.

## Reproduction

Complete the [parent study](../README.md) first and use its output directory. Run each shell on its original GPU with the same variables. Only seed 711 is required for this validation check.

```bash
python -m benchmarks.situ_live_readout "$opt" --out "$OUT"
# After both workers finish
python -m benchmarks.report_situ_live_readout --out "$OUT"
python -m pytest -q tests/test_situ_finish.py tests/test_situ_live_readout.py tests/test_situ_last_report.py
```
