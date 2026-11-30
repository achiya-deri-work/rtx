# RTX_FA4 numerical and training qualification

On the RTX 5070 Laptop GPU, the expanded suite exposed three gradient failures in the original sink backward. The corrected implementation passed all 37 targeted GPU tests and all 36 randomized comparisons on each supported stack, Torch 2.14.1+cu132 and 2.15.0+cu132. These results cover the attention operator and a short projected-attention training loop. Long-run model convergence, multi-GPU training, and subnormal probability tails remain unqualified. [Evidence](fa4_training_stability.json)

## What the original checks missed

- With one real key, logit 1, value 1 and sink logit −7, the BF16 output rounds to 1. The original backward used this rounded output as the softmax mean. It returned zero for real-key score gradients that should be about 0.000335.
- With one value vector [1, 3] and upstream gradient [3, −1], the exact score gradient is zero. Rounding the two output lanes separately introduced a spurious gradient.
- With a real logit and sink logit both equal to 2²⁴, each should receive half the mass. Adding log(2) to that offset loses the increment in FP32. Reconstructing probabilities from the stored absolute log-sum-exp then gave incorrect gradients.

The corrected backward centers scores, computes real and sink probabilities separately, and accumulates the softmax derivative relative to a maximum-score real key. It uses deterministic tiled query and KV reductions. The three original failures, the disabled-sink cases and the odd GQA grouping each have an analytical regression. The extreme logit case tests invariance to a common offset. [Analytical tests](../tests/test_fa4_numerical_edges.py)

## Configurations and numerical errors

The matrix tests 12 shapes with three seeds on each stack. Inputs and upstream gradients are identical to the oracle's. The reference materializes each sequence in chunks of 128 queries, computes FP32 softmax with TF32 disabled, and uses PyTorch autograd. Each tensor independently must satisfy an L2 error norm ≤ 2.5% of its reference norm + 0.00002 and maximum absolute error ≤ 6% of its reference maximum absolute value + 0.00002. The analytical suite also gates individual small gradients so a large tensor norm cannot hide a lost contribution.

| Tensor | Worst relative L2 | Largest absolute error | Reference peak on the maximum-absolute-error case |
|---|---:|---:|---:|
| O | 0.234% | 0.00971 | 4.06 |
| dQ | 0.253% | 0.08190 | 21.58 |
| dK | 0.252% | 0.01903 | 5.41 |
| dV | 0.239% | 0.03134 | 9.53 |
| dSink | 0.00147% | 0.0000074 | 3.76 |

Coverage includes dense and packed MHA, MQA and GQA, 32 query heads, 32 packed sequences, 3:1 and 5:1 query/KV head ratios, D64/D128, causal and bidirectional masking, four scaling policies, empty sequences, separate Q and KV lengths, and all three sink modes. The matrix straddles the packed dispatch boundary at 1,023/1,024/1,025 tokens. The largest full-sequence examples are 4,097 × 4,159 dense and 4,099 × 4,171 packed. A separate case covers one query over 8,193 keys. [Matrix, shapes and oracle](../benchmarks/qualify_fa4_numerics.py)

## Training, graphs and memory

Both stacks passed fullgraph training and packed CUDA graph replay with changing offsets. The extended tests compare checkpointed BF16 autocast projections to explicit attention under both checkpoint policies, with two microbatches per update and three SGD momentum updates. They check input and projection gradients and parameter changes. Other checks freeze subsets of Q/K/V and the sink, exercise losses on private LSE, and switch between inference and training. [Training tests](../tests/test_fa4_training_usage.py) · [Public operator tests](../tests/test_fa4_attention.py)

Two CUDA streams passed independent output and gradient comparisons. At 0, 16, 32, 48 and 64 post-warmup forward/backward calls, live allocated bytes were identical at all five checkpoints on each stack. The starting level differs between processes because the 2.14 and 2.15 suites were grouped differently. NVIDIA Compute Sanitizer could not initialize the WDDM debugger interface on this host, so device memory-access instrumentation remains unverified. [Runtime tests](../tests/test_fa4_runtime_stability.py)

## Ordinary BF16 backward

The default ordinary path uses pinned FA4. On logits [1, −7], values [1, 0] and unit upstream gradient, RTX, pinned FA4 and forced Torch FA2 all returned zero for the dominant key's scalar dK. FP64 gives 0.00033524. At the extreme of two tied logits equal to 2²⁴, the correct dV is [0.5, 0.5]. RTX and pinned FA4 gave [0.25, 0.25], and Torch FA2 gave [1, 1]. Aggregate BF16 accuracy on ordinary random inputs coexists with these per-component limits. Passing a per-query tensor filled with `-inf` retains ordinary attention semantics and selects the centered backward. That path passed both examples. [Baseline comparison and exact tensors](fa4_training_stability.json)

## Cost of the corrected sink gradient

These are timings of the initial numerical repair. The [optimized sink kernels](fa4_sink_optimization.md) retain the centered reduction and have separate timing and qualification results.

On Torch 2.15, supplied-sink forward plus backward took **108.4 µs** for packed causal GQA128 [129, 257], up from **74.2 µs** on the original wheel. Dense bidirectional MHA64 at length 1,024 took **466.1 µs**, up from **250.4 µs**. These are medians of eight paired, order-balanced CUDA-event blocks of 40 warmed replays. Both builds received identical inputs. The additional work is confined to calls that enable the sink implementation. [Timing harness](../benchmarks/bench_fa4_sink_training.py) · [Block timings, backward-only measurements and kernel names](fa4_training_stability.json)

## Reproduction

Run in each supported environment on an SM120 GPU. The JSON stores the seed, geometry and errors for every randomized result.

```bash
python -m pytest -qs tests/test_fa4_*.py
python benchmarks/qualify_fa4_numerics.py --output /tmp/fa4-numerics.json
```
