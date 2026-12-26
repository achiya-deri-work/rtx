# Tied vocabulary and prenorm in H128 training

[Step times, memory and validation](times.csv) · [Precision ratios](ratios.csv) · [Layout screen](head_screen.csv) · [Isolated tied gradients](gradient.csv) · [Previous attention study](../attention/README.md)

## Results

**Keep the 272-row physical head. Choose regen when memory matters.** Neither decoder clears 1.30× for the complete update. E64 clears it for forward plus backward alone. The residual experiment ran slower on both cards and stays off.

| Model | Layout | MXFP8 ms | NVFP4 ms | F+B | Full step | NVFP4 targets/s | NVFP4 peak MiB | NVFP4 validation loss |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| E64 | Previous | 60.39 | 47.94 | 1.302× | 1.260× | 683,591 | 6,714 | 0.88648 |
| E64 | Head | 59.02 | 46.67 | 1.306× | 1.265× | 702,121 | 6,634 | 0.88349 |
| E64 | Head + regen | 59.26 | 46.79 | 1.302× | 1.266× | 700,310 | 6,378 | 0.88641 |
| E64 | Head + early | 59.25 | 46.77 | 1.304× | 1.267× | 700,558 | 6,451 | 0.88641 |
| E64 | Head + regen + residual | 60.08 | 47.60 | 1.305× | 1.262× | 688,418 | 6,378 | 0.88796 |
| E128 | Previous | 43.84 | 37.02 | 1.238× | 1.184× | 885,052 | 5,916 | 0.91785 |
| E128 | Head | 42.53 | 35.69 | 1.244× | 1.192× | 918,100 | 5,880 | 0.91911 |
| E128 | Head + regen | 42.88 | 35.88 | 1.242× | 1.195× | 913,344 | 5,658 | 0.91857 |
| E128 | Head + early | 42.85 | 35.86 | 1.241× | 1.195× | 913,763 | 5,716 | 0.91857 |
| E128 | Head + regen + residual | 43.38 | 36.62 | 1.235× | 1.185× | 894,718 | 5,687 | 0.91809 |

Head-only NVFP4 training improved by 2.7% on E64 and 3.7% on E128. The same change saved 1.37 and 1.32 ms for MXFP8. Keeping the aligned MXFP8 times fixed leaves 1.27 ms and 2.98 ms to save on the NVFP4 side. At equal tokens, aligned-head NVFP4 loss was 0.01284 and 0.02189 higher than MXFP8. The effect of alignment on NVFP4 loss relative to the previous run was −0.00299 and +0.00126. No quality advantage is established.

## Conditions

This is a follow-up to the deterministic paired QK, BF16 SDPA and direct NVFP4 dQKV study. Every row uses the same four-block decoders, the same screened schedules and the same 32,768 targets per update. QKV and O projections, shared SiTU and routed SiTU run in the indicated precision in both directions. NVFP4 uses optimizer-published expert maxima. We retain independent QKV head updates, five-step Muon and AdamW on the remaining parameters. The input and output embeddings are tied.

Each row is a separate process comparing MXFP8 and NVFP4 on one HOME RTX 5090. E64 D1024 top-8 uses GPU 1. E128 D768 top-4 uses GPU 0. The benchmark compiles the model and objective fullgraph, then captures the entire step including the optimizer. The first 12 steps cover warmup, capture and initial replay. Timing covers four blocks of 128 steps per arm. The 16 samples per arm average 32 updates each. The sequence of blocks is ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps and labels reversed on GPU 1. Phase measurements use separate captures. Setup peak is the additional memory allocated at peak over constructing and warming that arm. It is not average usage. Timing excludes the five validation checks, setup and search.

The report verifies starting weights, data and holdout hashes, step counts, schedules, parameter count, device, plan and finite metrics. The input is causal TinyStories with 64 sequences of length 512, seed 711. Cross-row changes below 1% are inconclusive. One 524-update run per variant is a numerical screen. Longer learning studies remain necessary.

## Output head

The only parameter of the head is still the original 257-row BF16 embedding. For the matrix product, append 15 zero rows to the weight. Slice the logits back to 257 immediately. Softmax, loss, argmax and optimizer state never include fictitious classes. Padding changes BF16 GEMM reduction order, so the result is not bitwise identical to the original. The [screen](head_screen.csv) measures forward, input gradient and weight gradient on fixed tensors, including padding. Of 13 alternatives, 272 rows produced the lowest median on both widths. Each candidate has ten averages of 16 CUDA Graph replays. Relative L2 differences from the original products were below 0.00016 for the selected layout.

The screen computes the head gradient separately. In the compiled complete model the original generated backward instead used a 257-row `addmm` with the embedding gradient as the addend. It appeared after the ordered embedding reduction. With 272 rows Inductor used `mm` early in backward and combined the real 257 rows later. The three-way [isolated gradient check](gradient.csv) uses the same BF16 inputs for the original addmm, separate 257-row mm plus add, and 272-row mm with a sliced result plus add. It excludes input padding to isolate the products. The held-out loss can move in either direction when changing layout.

| Isolated tied gradient | E64 µs | E128 µs | Relative L2 vs FP32, E64 / E128 |
|---|---:|---:|---:|
| 257, addmm | 731 | 752 | 0.00166 / 0.00166 |
| 257, mm then add | 206 | 156 | 0.00234 / 0.00234 |
| 272, mm then slice and add | 96 | 82 | 0.00234 / 0.00234 |

Each isolated sample covers 24 graph replays with 16 samples per alternative. The addmm saves one BF16 rounding. Its measured time is sensitive to the surrounding workload. The isolated check explains the direction of the change. Only paired full training measures the net gain.

In the [new Nsight Systems traces](kernels.csv), the BF16 weight-gradient GEMM took 94 µs on E64 and 78 µs on E128 for the NVFP4 arm. The [previous trace](../attention/kernels.csv) measured 1,294 and 1,320 µs for the combined operation. The new times exclude the separate split-K reduction and tied addition. All four traces reproduced the first 24 training observations per arm, including 12 measured graph replays. Compare the unprofiled step times above for net savings.

## QKV prenorm

The new path writes the row operand in the RMSNorm epilogue. The column operand for dW has its own scales. The two versions differ only in when it is produced.

* **regen** keeps the original BF16 residual and FP32 reciprocal RMS. It reconstructs the normalized input in registers during the backward column pack.
* **early** produces those columns in forward and retains them for backward. There is no separate normalized BF16 copy in either version.

Both versions preserve the same per-token normalization, affine and QK prologue. D768 now uses three 256-channel chunks per warp. The larger widths use the same eight-row QK affine partials as the direct projection control. The tests compare packed operands to an explicit normalized source and check outputs, input and parameter gradients and random-number state.

Both models reproduced all 524 loss, accuracy and gradient-norm triples and the five validation readings exactly between early and regen within each precision. Their complete steps were within 0.1%. Saving columns moved work into forward, increasing peak memory relative to regeneration by 72.5 MiB on E64 and 57.3 MiB on E128 for NVFP4, 131 and 99 MiB for MXFP8. Fusing the RMSNorm changes reduction order relative to the separate Inductor norm. The exact equality applies only to the two column schedules.

The **residual** run starts from regen and combines the FFN prenorm adjoint with the skip gradient in one warp-local reduction. The forward remains compiler-visible. The backward uses eight rows per warp and accumulates affine gradient partials in FP32. The extra rounding difference requires a separate learning check.

## Reproduction

Use the same environment as the [paired attention run](../attention/README.md), including CUDA visibility, the Torch 2.15 cu132 environment and CUBLAS_WORKSPACE_CONFIG. From the checkout for E64 on GPU 1, with fresh output files, run

```bash
python -m benchmarks.probe_situ_h128_head 1024 head1024.json
python -m benchmarks.probe_situ_h128_addmm 1024 addmm64.json
python -m benchmarks.compare_situ_h128_attention 64 packed hpr64head.json --align-head
python -m benchmarks.compare_situ_h128_attention 64 packed hpr64regen.json --align-head --prenorm regen
python -m benchmarks.compare_situ_h128_attention 64 packed hpr64early.json --align-head --prenorm early
python -m benchmarks.compare_situ_h128_attention 64 packed hpr64residual.json --align-head --prenorm residual
```

For E128 use GPU 0, width 768, and 128 in place of the expert count. To regenerate CSV files from the archived measurements run `python -m benchmarks.report_situ_h128_prenorm`. This comparison leaves the public precision and training defaults unchanged.

For the kernel table profile `python -m benchmarks.profile_situ_published_model hpr64head.json` and the corresponding E128 file with Nsight Systems, CUDA Graph node tracing and the cudaProfilerApi capture range. Export both to SQLite. Run `python -m benchmarks.report_situ_model_trace kernels.csv trhpr64head.sqlite trhpr128head.sqlite --split-gemm`.
