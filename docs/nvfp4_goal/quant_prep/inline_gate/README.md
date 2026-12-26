# Quantizing BF16 input inside tiny NVFP4 expert GEMMs

The [CuTe prototype](../../../../benchmarks/situ_inline_gate.py) wins every timing group for all ten cases at 4–64 slots per expert. E32 D512 top four at 512 tokens wins 1.33–1.51× over the best separate preparation found in the screen. By 1,024 tokens that ratio falls to 0.88–0.91×. At the same 1,024 tokens E128 D768 top four still wins 1.18–1.21×. Use the per-expert row count when offering this candidate. The exact transition between 64 and 128 rows remains open.

The [follow-up tuning study](tuning/README.md) adds an opt-in search over row count, K tile, warps and exchange buffers.

## What runs on chip

The old short kernel gathers already packed rows. Here a CTA owns 16 rows of one expert. Sixteen warps quantize four 64-column panels together, exchange packed words and scales via double-buffered shared memory and run SM120 block-scaled MMA. Each warp owns 16 gate/up columns. The whole variant exchanges the FP32 SiTU values on chip, applies the existing NVFP4 4/6 fit and issues two K64 down MMAs per output fragment. Only the BF16 per-slot output needs to be materialized for FP32 combine. A separate row scan preserves exact equalization and the input-wide outer factor. More than 512 tokens use the existing two-stage factor reduction. The weight banks are frozen and already packed.

On the small pools this cuts kernel launches and global writes. For larger pools each token gets quantized once per assignment and each stripe rereads the weights. The regular path packs the token once and benefits from greater weight reuse. This is an explanation from the layouts. The measurements do not isolate each effect.

## Held-out timings

Times are pooled median microseconds per routed layer. Each arrow goes from separate preparation to the whole CTA. Speedup pairs are for one invocation per graph and eight invocations per graph, respectively. MX uses the faster screened packed MXFP8 schedule. Each ratio compares two arms on the same GPU. Board and graph size change together across the two replicates so their difference cannot isolate launch overhead. The longer graphs check robustness to replay granularity. The one-call timings often bunch at multiples of about 2.05 µs.

| E | D | Top k | Tokens | Slots | Single µs | Eight µs/call | × prior NV | × MX | Worst group × prior NV |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 512 | 4 | 32 | 4 | 14.33 → 10.25 | 12.59 → 8.99 | 1.399 / 1.400 | 1.225 / 1.253 | 1.398 |
| 32 | 512 | 4 | 96 | 12 | 14.33 → 10.25 | 12.80 → 9.47 | 1.399 / 1.351 | 1.399 / 1.324 | 1.328 |
| 32 | 512 | 4 | 128 | 16 | 14.34 → 10.25 | 11.52 → 8.79 | 1.399 / 1.310 | 1.399 / 1.397 | 1.310 |
| 32 | 512 | 4 | 256 | 32 | 14.34 → 10.25 | 12.54 → 9.22 | 1.399 / 1.361 | 1.599 / 1.527 | 1.361 |
| 32 | 512 | 4 | 384 | 48 | 16.38 → 12.29 | 13.57 → 9.59 | 1.333 / 1.414 | 1.334 / 1.547 | 1.333 |
| 32 | 512 | 4 | 512 | 64 | 16.39 → 12.29 | 15.88 → 10.49 | 1.334 / 1.514 | 1.334 / 1.560 | 1.334 |
| 32 | 512 | 4 | 1024 | 128 | 14.34 → 16.38 | 13.82 → 15.26 | 0.876 / 0.906 | 1.000 / 0.989 | 0.876 |
| 32 | 512 | 4 | 2048 | 256 | 18.43 → 28.63 | 17.66 → 27.76 | 0.644 / 0.636 | 0.930 / 0.916 | 0.632 |
| 32 | 512 | 4 | 4096 | 512 | 28.69 → 45.11 | 29.43 → 47.68 | 0.635 / 0.620 | 0.951 / 0.909 | 0.611 |
| 32 | 512 | 4 | 8192 | 1024 | 52.86 → 84.35 | 54.58 → 92.07 | 0.622 / 0.594 | 0.866 / 0.841 | 0.593 |
| 36 | 768 | 6 | 96 | 16 | 17.35 → 14.34 | 15.35 → 11.78 | 1.211 / 1.304 | 1.285 / 1.361 | 1.207 |
| 64 | 1024 | 8 | 256 | 32 | 25.38 → 18.43 | 23.05 → 15.91 | 1.377 / 1.449 | 1.556 / 1.652 | 1.371 |
| 128 | 768 | 4 | 512 | 16 | 22.52 → 15.76 | 19.96 → 13.35 | 1.433 / 1.495 | 2.087 / 2.308 | 1.420 |
| 128 | 768 | 4 | 1024 | 32 | 26.62 → 22.50 | 25.40 → 21.04 | 1.183 / 1.207 | 1.820 / 1.954 | 1.182 |

The gate-only arm also quantizes X in the mainloop. It writes the packed SiTU output for a separate down kernel. At 256 tokens on E32 the eight-call medians were 12.54 µs for prior NV, 9.47 µs for inline gate and 9.22 µs for the whole CTA. That suggests most of this case's gain is available without fusing the second GEMM. The two new arms also differ from the prior kernel in thread count and work distribution.

## Scope and reproduction

Two HOME RTX 5090s, Torch 2.15.0+cu132 and CuTe DSL 4.9. Timings include live BF16 input, equalization, routed H128 gate/up, SiTU, down and weighted combine. Assignments are provided. This excludes routing, shared experts, the rest of the model and packing updated weights. There is no backward or saved state in this frozen inference study. Public dispatch remains unchanged.

The [driver](../../../../benchmarks/compare_situ_inline_gate.py) checks exact output equality against frozen NVFP4 TMA after changing routes, inputs at four scales including zero and combine weights. All timed arms use CUDA graphs. Select using five separate screening samples, then hold the choices fixed for four ABBABAAB / BAABABBA / BAABABBA / ABBABAAB groups with four-second gaps, swapping labels on GPU 1. Additional MX and gate-only measurements bracket these groups. Each group has four samples per arm with 256 calls per sample. Speedup is the reciprocal median of the four within-group candidate/control ratios. No learning comparison is inferred from these checks.

[Single GPU 0](iq0.json) · [Single GPU 1](iq1.json) · [Eight GPU 0](eight0.json) · [Eight GPU 1](eight1.json) · [Replay tests](../../../../tests/test_situ_fused_studies.py)

```bash
driver=benchmarks.compare_situ_inline_gate
CUDA_VISIBLE_DEVICES=0 python -m "$driver" iq0.json --ids 0 1 2 6 3 4 5
CUDA_VISIBLE_DEVICES=1 python -m "$driver" iq1.json --ids 10 8 7 9 11 12 13 --reverse
CUDA_VISIBLE_DEVICES=0 python -m "$driver" eight0.json --ids 13 7 8 9 10 11 12 --copies 8 --repeats 32
CUDA_VISIBLE_DEVICES=1 python -m "$driver" eight1.json --ids 6 0 1 2 3 4 5 --reverse --copies 8 --repeats 32
```

## What was tuned

This was a benchmark search. The [GPU 0](screen/inw0.json) and [GPU 1](screen/inw1.json) preliminary screens cover seven small shapes. The gate-only variant tried 4, 8 and 16 warps. The whole variant tried 8 and 16 warps. Both tried loop unroll 2 and 4. Sixteen warps won all seven whole-CTA screens. In the held-out comparisons we kept 16 warps fixed and selected between those two unroll settings per shape and board. At D512 there are only two iterations, so the nominal split between settings is weak evidence. There was no persistent RTX first-hit tuning or public dispatch change.

| Warps | Rows per CTA | Gate/up columns per CTA | Columns per warp | K per iteration | Shared buffer stages |
|---:|---:|---:|---:|---:|---:|
| 4 | 16 | 256 | 64 | 64 | 2 |
| 8 | 16 | 256 | 32 | 128 | 2 |
| 16 | 16 | 256 | 16 | 256 | 2 |

The exchange uses alternating shared buffers with a block barrier per iteration. It does not use an asynchronous TMA pipeline. No independent M, N, K or buffer-depth sweep was performed. The 8-warp and 16-warp paths also change the SiTU exchange relative to 4 warps. Racecheck reported zero hazards on two filtered launches for E32 with four slots.
