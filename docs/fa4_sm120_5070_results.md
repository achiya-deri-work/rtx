# FA4 BF16 attention on the RTX 5070 Laptop GPU

November 29, 2026. **Use upstream PR #3109 as the training baseline. Keep its existing output rescaling and two-wide dQ reduction as defaults on this laptop.** Across eight cases the PR delivered **1.100×** combined forward + backward throughput relative to pinned main. The zero-threshold output-rescale skip delivered **0.998×** combined versus the PR. The strip-based bulk dQ variant delivered **0.870× backward** across the seven dense cases where it was eligible, equivalent to about 15% longer backward latency. The [evidence bundle](fa4_sm120_5070_results.zip) includes experimental patches, drivers, raw samples, numerical errors and profiler records. These are isolated experiments on [main at 6de69f35](https://github.com/Dao-AILab/flash-attention/tree/6de69f35) and [#3109 at 06464389](https://github.com/Dao-AILab/flash-attention/tree/06464389).

## Measurements by shape

Batch 1, eight query heads, equal Q/K and V head widths. GQA uses two KV heads. Packed GQA uses two sequences of 129 and 257 tokens. Times are CUDA graph replay. Each speedup is the median of ten paired baseline/candidate ratios, so a number above one favors the candidate. The final column compares backward with the original PR. The packed case deliberately falls back in the bulk variant.

| Sequence | D | Heads / mask | #3109 combined µs | #3109 vs main, combined | Skip vs #3109, forward | Skip vs #3109, combined | Bulk vs #3109, backward |
|---|---:|---|---:|---:|---:|---:|---:|
| 257 | 64 | MHA, full | 37.5 | 1.093× | 1.020× | 1.000× | 0.875× |
| 512 | 64 | MHA, causal | 53.6 | 0.994× | 1.053× | 0.997× | 0.852× |
| 512 | 128 | GQA, full | 128.8 | 1.106× | 0.988× | 0.993× | 0.892× |
| 2048 | 128 | MHA, causal | 786.9 | **1.269×** | 0.994× | 1.000× | 0.873× |
| 2048 | 64 | GQA, full | 780.1 | 1.107× | 0.991× | 0.996× | 0.835× |
| 2048 | 128 | MHA, full | 1596.6 | **1.239×** | 0.993× | 0.989× | 0.877× |
| 4096 | 128 | GQA, causal | 3275.8 | 1.088× | 0.994× | 1.005× | 0.891× |
| 129 + 257 | 128 | Packed GQA, causal | 76.1 | **0.943×** | 1.068× | 1.004× | 1.001× (fallback) |

The #3109 geomeans were 1.058× forward, 1.107× backward and 1.100× combined. Packed GQA is the clearest exception. Its forward was 1.242×, its backward was 0.898× and its combined time increased. This table is an equal-weight shape comparison. A model step will weight those shapes differently.

## What each implementation changed

**Zero-threshold rescaling.** The patch tests the existing FP32 row factors. A warp votes on whether any lane owns a row with a factor unequal to one. The warp skips its fragment multiplies when the vote is empty. It leaves the normalization origin, row sums, final normalization and pipeline handshakes alone. The forward-only geomean was 1.012×, with gains concentrated in short cases. Across the four dense cases at S≥2048, forward ratios were 0.991–0.994×. The combined timing did not justify a global change.

**Strip-based bulk dQ.** Each consumer retains its FP32 partials until it has finished reading dS. A consumer barrier then permits reuse of the dS shared allocation for a contiguous row-major strip. One lane issues a bulk FP32 add per strip after an async-proxy fence. Completion and a consumer barrier protect reuse of the strip. This tests a synchronous-drain implementation using up to 16 rows per strip, with no increase in allocated shared memory. The result applies to this design. An overlapping multi-buffer implementation would have a different storage and synchronization cost.

**Two backward controls.** The four-wide version shuffles two FP32 values from an adjacent lane, then the owning lane issues one aligned four-wide global reduction. The unique-owner control selects #3109's existing separate dK/dV and dQ kernels, which add a pass over the inputs. Across three order-balanced training cases (D128/S2048 causal MHA, D64/S2048 full GQA, D128/S4096 causal GQA), the original two-wide route beat all three. Relative backward throughput was 0.953× four-wide, 0.872× bulk and 0.744× separate dQ. The four-wide result depends on this shuffle-based layout.

## What the profiler showed

For D128/S2048 causal MHA, #3109 combined replay fell from upstream main's 999.5 µs to 786.9 µs (separate medians). A single Nsight Systems trace of #3109's ordinary call attributed 66.3% of GPU kernel time to the fused backward kernel, 31.0% to forward, 1.9% to backward preprocess and 0.8% to postprocess. Nsight Compute records below are for the named main kernel alone.

| Counter | #3109 forward | Skip forward | #3109 backward | Bulk backward |
|---|---:|---:|---:|---:|
| Local-memory load sectors | 516,480 | 0 | 0 | 0 |
| Local-memory store sectors | 294,400 | 0 | 0 | 0 |
| Tensor-pipe active, % of peak sustained active | 93.13 | 92.61 | 94.25 | 82.42 |
| Active warps, % of peak sustained active | 16.53 | 16.54 | 18.73 | 18.73 |
| Barrier stalls per active warp, % | 0.76 | 0.82 | 19.97 | 26.73 |

Disassembly confirmed the intended operations. The forward skip emitted five static vote sites and changed the entry resource record from 255 registers and a 64-byte stack to 240 registers and no stack. The bulk backward replaced eight static paired reduction sites with two bulk FP32 reduction sites and retained 168 entry registers and a zero-byte stack. The four-wide control emitted native four-wide reductions and had a 32-byte stack.

The forward skip eliminated measured local-memory traffic in this capture, yet the tensor pipe was already highly active and combined replay stayed essentially level. The bulk backward increased barrier stalls by 6.76 percentage points and lowered tensor-pipe activity by 11.83 points at the same measured active-warp percentage. That supports synchronization and staging cost as the explanation for its regression. Local-memory sectors count requests at L1TEX and cannot be read as DRAM bytes.

## Correctness and timing scope

The initial run compared O, natural-log LSE, dQ, dK and dV with explicit FP32 attention and PyTorch autograd on the same BF16 inputs. The independent implementation computed each KV head's group of query heads together, and handled the two packed sequences independently. TF32 was disabled. Every candidate had to return finite values and clear a relative L2 gate of 0.025 on O/gradients and 0.0001 on LSE before timing. The evidence records peak absolute and relative error for each tensor.

The paired driver hashed the BF16 O and FP32 LSE tensors. #3109, the skip variant and the bulk variant were bitwise identical on all eight cases. The skip and #3109 also returned identical O/LSE bits on flat logits, a rising tile bias and unequal Q/K lengths with a fully masked causal prefix. Fully masked rows returned zero O and negative-infinite LSE. Across the random timing matrix and the supplemental control runs, the worst relative L2 errors were 0.00227 for O, 7.07e−8 for LSE, 0.00256 for dQ and dK, and 0.00240 for dV. Gradient qualification uses numerical error because independent cross-CTA reductions can accumulate in different orders. The tested modes are dense and packed self-attention, without dropout or custom score functions.

Hardware was one 36-SM RTX 5070 Laptop GPU with 32 MiB L2 and approximately 8 GiB VRAM under WSL, driver 610.88. Torch was 2.13.0+cu132, CuTe DSL 4.7.0 and QuACK 0.6.4. Each variant used its own source tree and CUDA context. Warmed graphs ran one implementation at a time, with five randomized orders and their reverses per phase. Combined graphs execute backward on the output of the captured forward. Timings exclude compilation, host dispatch, the FP32 oracle and profiling. Hardware clocks and power were unmanaged. Close short-kernel differences should be interpreted in that setting. Full raw timing blocks, the separately collected Nsight Systems trace, Nsight Compute CSVs and reproduction instructions are included in the bundle.
