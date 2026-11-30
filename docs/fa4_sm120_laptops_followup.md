# FA4 short packed GQA and dense dQ on two SM120 laptops

The short packed patch recovered the original backward regression on both laptops. For causal BF16 self-attention with head dimension 128, eight query heads, two KV heads and packed lengths [129, 257], its forward-plus-backward graph took 65.1 µs on the RTX 5070 Laptop and 79.1 µs on the RTX 5060 Laptop. It beat both upstream main and #3109 in all ten matched timing blocks on each GPU. The dense two-strip dQ experiment ran correctly and slowed down both GPUs.

[Applicable packed patch](fa4_sm120_short_packed_gqa.patch) · [Raw timing blocks, validation, source patches, traces, CUBINs and reproduction scripts](fa4_sm120_laptops_followup.zip)

## Original packed regression

All entries are median CUDA-graph replay times in microseconds. Combined replay runs backward with the captured forward outputs.

| GPU | Upstream main backward | #3109 backward | Patch backward | Upstream main combined | #3109 combined | Patch combined |
|---|---:|---:|---:|---:|---:|---:|
| 5070 Laptop | 55.9 | 63.4 | **51.9** | 71.9 | 76.2 | **65.1** |
| 5060 Laptop | 67.6 | 76.0 | **61.9** | 84.4 | 90.6 | **79.1** |

The patch uses a 32-query × 64-key tile, four compute warps and one stage each for Q and dO. This selects the existing consumer kernel without the dedicated TMA producer. The host keeps the existing head-splitting heuristic. For the original case it splits each KV head across four CTAs per KV tile. On the 5070, forcing one or two splits on the original tile cost 153.6 and 90.7 µs respectively in the initial screen. Four splits took 63.4 µs.

Split heads accumulate dK and dV in FP32. The patch allocates the two scratch buffers together so they share a zero fill. For contiguous gradient outputs, one Triton launch reads all three FP32 accumulators, applies the Q/K scale, converts to BF16, and writes the packed tensors using each sequence's Q and K offsets. A 5070 Nsight Systems capture counted seven backward kernels for #3109 and four with the patch. The main attention kernel went from 48.0 to 44.0 µs. Three conversions totaling 7.9 µs became one 2.1 µs conversion. Two fills totaling 3.6 µs became one 1.5 µs fill. These attributions are from individual traces. The table above uses independent unprofiled timing blocks.

Both changes contributed. In a second interleaved series on the 5070, keeping #3109's original 32×128 tile and combining the allocation and conversions took 57.1 µs. The 64×64 tile with the same conversion took 56.8 µs. The 32×64 combination took 52.2 µs, against 63.4 µs for #3109. On the 5060 those times were 69.6, 72.2, 65.9 and 79.2 µs, respectively. The first series also measured the 32×64 tile alone at 57.5 µs on the 5070 and 67.5 µs on the 5060.

## Effect of sequence lengths

Each speedup is the median of ten matched #3109-time / patch-time ratios. Absolute medians above are calculated separately for each variant, so their ratios can differ slightly from these estimates.

| Packed sequence lengths | 5070 backward | 5070 combined | 5060 backward | 5060 combined |
|---|---:|---:|---:|---:|
| 129, 257 | 1.220× | 1.169× | 1.262× | 1.164× |
| 257, 129 | 1.287× | 1.228× | 1.077× | 1.054× |
| 0, 31, 129, 0, 65 | 1.469× | 1.375× | 1.381× | 1.262× |
| 64, 64, 64, 64 | 1.442× | 1.492× | 1.370× | 1.434× |
| 1, 511 | 1.061× | 1.057× | 1.018× | 1.019× |
| 386 | 1.086× | 1.074× | 1.057× | 1.035× |
| 1, 5, 7, 13 | 1.771× | 1.545× | 1.589× | 1.364× |

The most skewed batch, [1, 511], remains a limitation. Upstream main's backward took 81.7 µs on the 5070 and 100.6 µs on the 5060. The patch took 87.6 and 107.9 µs. The alternate tile and fusion-only tests did not identify a consistent winner for that shape. The combined times of main and the patch were within 1 µs on both GPUs.

## Dense two-strip dQ

For dense causal MHA at batch 1, sequence length 2048, eight heads and D128, the experiment divides the same 8 KiB of shared dS storage into two independently reusable eight-row strips. One lane issues and commits a bulk FP32 add after each strip is populated. Reuse waits for the older group's shared reads. The next iteration can execute QK, softmax and dP before draining the prior reads to overwrite dS. The final iteration drains outstanding reductions. The older synchronous control used one 16-row strip. The generated native two-strip kernel contains four static UBLKRED.G.S.ADD.F32.RN sites, uses 168 entry registers and has zero stack bytes. Both laptops produced byte-identical two-strip CUBINs.

| GPU | #3109 paired-vector backward, µs | Synchronous strip, µs | Two strips, µs | Two-strip matched throughput vs #3109 |
|---|---:|---:|---:|---:|
| 5070 Laptop | **548.8** | 627.1 | 630.1 | 0.875× |
| 5060 Laptop | **797.3** | 883.5 | 898.0 | 0.881× |

The repeat Nsight Compute captures on the 5070 measured tensor-pipe activity of 93.6% for #3109 and 80.9% for two strips. Barrier stalls per active warp rose from 19.9% to 28.5%. On the 5060 the corresponding figures were 93.4% to 36.1%, and 19.7% to 49.7%. An independent first capture reproduced the large 5060 counter difference. Its magnitude is specific to profiling and does not predict the unprofiled slowdown directly. Registers and shared memory each limited residency to one CTA per SM in all three designs on both GPUs. Active warps stayed around 18.7% of peak, and measured local load/store sectors were zero. Overlapping the drain did not recover the cost of staging dQ in shared memory and synchronizing consumers. Keep #3109's paired-vector reductions for this dense case.

## Qualification and scope

The packed dispatch is restricted to BF16 causal D128, eight Q heads, two KV heads, packed Q and K totals each at most 512, and at most eight sequences. It excludes deterministic, local, block-sparse, custom mask/score, learnable-sink, and seqused paths. Gradient fusion additionally requires a split across heads, ordinary device execution and contiguous gradient destinations. The existing postprocess handles strided destinations.

Both laptops passed independent FP32 checks of O, natural-log LSE, dQ, dK and dV on eight packed geometries including 514 tokens for the fallback. The largest relative L2 error across these compact runs was 0.00318 for the gradients, 0.00198 for O and 7.53e−8 for LSE. The dense two-strip case stayed below 0.00250 on all five tensors. Four additional seeds per laptop exercised the public varlen autograd entry point, including unequal Q/K lengths, fully masked query rows, empty Q or K segments and a nondefault softmax scale. The same inputs passed the strided preallocated-gradient fallback. These experiments qualify warmed eager CUDA graphs and public eager autograd on the tested machines. Full upstream CI, torch.compile integration, model training and cross-version qualification remain open.

The bases were upstream main 6de69f35f73de320fb4340a408755a6a14fb1f06 and PR #3109 at 064643897f27c3d7b2058743d9e4dbdbf0d66325. The two machines used Torch 2.13.0+cu132, CuTe DSL 4.7.0, QuACK 0.6.4 and WSL. Drivers were 610.88 on the 5070 and 621.14 on the 5060. Each variant had an independent CUDA context. Each phase used five shuffled orders and their reverses. CUDA events timed serial warmed graph replays, excluding CPU dispatch and JIT compilation. Clocks and desktop activity were unmanaged. Interpret the smallest differences accordingly.
