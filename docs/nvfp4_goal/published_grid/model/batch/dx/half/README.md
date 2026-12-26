# H128 expert projection with 64-channel scratch

[Training measurements](steps.csv) · [Routed directions](directions.csv) · [Projection sweep](screen.csv) · [Tuning](search.csv) · [Reproduction](protocol.md)

At 262,144 assignments, an expanded BF16 panel of 128 channels occupies 64 MiB. The new CuTe schedule cuts it to 32 MiB by computing and reducing 64 channels at a time. Both models reached the same result as their respective earlier implementations at each of 524 steps and five validation checks in each precision. **E64 exceeds the 1.30× complete-update target. E128 still needs 2.10 ms per step at the measured MXFP8 time.**

## Complete updates on HOME RTX 5090

Both models use four decoder blocks, 512 causal targets per sequence, BF16 SDPA, SiTU experts, Muon and AdamW. NVFP4 uses current optimizer-published weight summaries. MXFP8 uses the saved SiTU expert implementation. The speedup divides the median MXFP8 time by the median NVFP4 time within one run. The old and new columns come from separate runs on the same GPU.

| Model | Original NVFP4 ms | New NVFP4 ms | MXFP8 ms | NVFP4 targets/s | F+B | Step | Weakest group |
|---|---:|---:|---:|---:|---:|---:|---:|
| [E64, D1024, top-8, 32K](final64.json) | [45.21](../hdxrepeat64.json) | 43.62 | 59.02 | 751,263 | 1.411× | 1.353× | 1.351× |
| [E128, D768, top-4, 64K](final128.json) | [63.56](../banks/scale/profile/fused.json) | 61.87 | 77.70 | 1,059,274 | 1.294× | 1.256× | 1.256× |

E64 gained 3.7% throughput and E128 gained 2.7%. Peak allocated memory during setup stayed near 6,634 MiB and 10,026 MiB. Halving the temporary did not materially change the whole-model peak.

The trajectory check compares the same precision, initial weights and token sequence before and after the implementation change. MXFP8 and NVFP4 still have distinct trajectories. At step 524, E128 validation loss was 0.78563 for MXFP8 and 0.81026 for NVFP4. E64 reached 0.87064 and 0.88349. These short runs test repeatability, with no new evidence for long-run equivalence.

## Expert bank and tuner

The [E64](bank64.json) and [E128](bank128.json) isolated measurements use fixed randomized routes on GPU 1. They include preparation, the expert GEMMs and routed reduction. The router, shared expert and optimizer are outside this measurement. Outputs, all four gradients and the post-replay RNG state matched the old NVFP4 path on three stochastic rounding seeds per shape. We also compared both formats to the FP32 oracle.

| Model | NVFP4 vs MXFP8 forward | Backward | Joint | Quick dynamic search, best original → new |
|---|---:|---:|---:|---:|
| E64 | 1.934× | 1.929× | 1.931× | [3.170 → 2.812 ms](search64.jsonl) |
| E128 | 1.934× | 1.746× | 1.804× | [3.036 → 2.596 ms](search128.jsonl) |

The dynamic search includes fresh weight scans. Each eight-trial session selected the split plan at trial four. Both [E64](selected64.json) and [E128](selected128.json) winners reproduced the reference outputs and gradients with zero recorded relative L2 error and reloaded in a fresh process. The complete models retained the original published weight preparation and derivative schedules, with just the projection settings changed.

## When to split

| E128 tokens | 128 → 64 down plus combine, µs | 128 → 64 input gradient, µs |
|---|---:|---:|
| [32K](half32.json) | 122.9 → 148.3 | 124.4 → 142.5 |
| [64K](half.json) | 563.0 → 306.8 | 487.3 → 263.8 |

The smaller working set helps at 64K and adds overhead at 32K. Each 128-channel panel now takes two GEMMs and two reductions, with the same total number of BF16 scratch elements written and read. Better cache reuse is consistent with the timing change. No DRAM counter measurement is implied.

The experimental `SiTUExpertSchedule` keeps `dx_panel=128` and `down_panel=128` for weight packing. With `half_panel=True`, each 128×64 CTA tile reads the selected half of B and its matching scale bytes from the native scale block. The other half uses the same scale block, with no reformatting or second weight encoding. Reduction still sums routes in rank order and writes directly to the final token view. The measured candidate uses `wide_down=False` and `dx_k128=False`. The dynamic square H128 training tuner includes the extra candidate for eligible large pools starting at 64 MiB of expanded 128-channel BF16 scratch. Smaller searches keep the old revision and cache keys. The explicit schedule default stays off.

## E128 trace after the changes

The [new trace](new64.csv) reproduced each format's first 24 training readouts, including 12 profiled steps. The [earlier trace](../banks/scale/profile/s64.csv) predates projection retuning and early repair as well as the smaller scratch. The median summed duration of TokenReduce fell from 1.623 ms to 0.853 ms per NVFP4 update despite the increase from 48 calls to 96. This is a cross-run profile comparison. The training table above isolates the scratch schedule against the already retuned control.

The shared BF16 FlashAttention backward took 3.91 ms. Cached striped Sinkhorn columns took 2.46 ms and quota selection took 1.46 ms. Two forward reductions containing residual addition and RMS normalization took 1.50 and 1.23 ms, with a related backward reduction at 1.80 ms. The 9.18 ms PingPongGemm entry combines several kinds of GEMM, so its duration cannot be attributed to the experts alone. Trace timings can overlap. Improving common work benefits both formats.
