# RTX_FA4 midrange training on the RTX 5070 Laptop

On December 1, 2026, lossless compression of the FP32 dQ scratch improved full BF16 training by 1.050× on packed 2K causal GQA64, 1.049× on packed 2K causal MHA128, and 1.010× on packed 4K causal GQA128. All three won six of six elapsed-time blocks and six of six SM-cycle blocks in a fresh, reversed-capture-order comparison against published commit `9fe9691`. The changed source digest is `bd98e711f9617928` when the runtime edit is applied to that commit. The local checkout also contains an independent linear-tuner experiment.

## Training coverage and external comparisons

The supplemental `--suite midrange` measures three additional workloads and preserves the frozen 25-case corpus and its input seeds. The table uses the most recent measured source for each row. Ratios are medians of the six paired reference-time/RTX-time ratios. Capacity uses useful BF16 work divided by the laptop's measured dense BF16 Tensor Core rate over the complete public forward and all three input gradients. MHA has eight query and eight KV heads, GQA has eight query and two KV heads. Each row uses Torch 2.15.0+cu132.

| Workload | Source | Training capacity | RTX vs. native FA2 | RTX vs. pinned FA4 |
|---|---|---:|---:|---:|
| Dense B8 × 512, bidi MHA64 | Published, unaffected | 77.12% | 1.079× | 1.010× |
| Dense B4 × 1,024, causal GQA128 | Published, unaffected | 68.60% | 1.089× | 0.992× |
| Packed B16, 768–1,024, causal MHA128 | Integrated | 69.64% | 1.112× | 1.067× |
| Packed B16, 512–2,048, causal GQA64 | Integrated | 78.51% | 1.093× | 1.071× |
| Packed B16, 512–2,048, causal MHA128 | Integrated | 77.67% | 1.091× | 1.052× |
| Packed B16, 2,048–4,096, causal GQA128 | Integrated | 83.38% | 1.045× | 1.004× |

Before the change, the new clustered MHA128 case measured 64.76% full-training capacity, 1.105× FA2 and 1.063× FA4. The standalone forwards of the three new workloads measured 79.87%, 84.42% and 75.51%, respectively, in table order. The two dense baseline runs retained slow first timing blocks. Ratios close to unity should be read as near parity. All six rows remain below the 1.20×-over-both-references or 94%-capacity threshold. The other frozen release rows were outside this measurement. [Baseline timings](fa4_ordinary_5070/midrange_training_5070.json) · [Baseline forward and training capacity](fa4_ordinary_5070/midrange_capacity_5070.json) · [Selected source timings](fa4_ordinary_5070/midrange_scratch_training_5070.json) · [Selected source training capacity](fa4_ordinary_5070/midrange_scratch_capacity_5070.json)

## Why compression helped

The backward graph clears an FP32 accumulator before several KV panels contribute to each query gradient. Zero-filled scratch is compressible. The selected path uses the existing CUDA driver allocator for a shared backing allocation covering dQ, row statistics and log-sum-exp scratch. Compression preserves all FP32 values and keeps memory linear in sequence length. MHA128 retains its final-stripe writer. GQA prepares adjacent heads together and uses the ordinary gradient converter. The original allocation and launch path handles unsupported or unavailable compressed allocations. The new dispatch requires the physical 36-SM SM120 and the measured shape/layout families.

In the 2K causal MHA128 prototype, Nsight Compute measured 62.66 MiB of DRAM writes in backward helpers on the published source and 1.10 MiB with compression. Main-backward DRAM reads fell from 241.71 to 161.29 MiB. The standalone main kernels otherwise had the same captured symbols. The fraction of traced training time spent running helpers without overlapping the main kernels fell from 8.77% to 5.45%. These numbers come from separate diagnostic captures. On the selected GQA64 integration, helper DRAM writes fell from 25.23 to 1.41 MiB and exposed helper time fell from 12.82% to 8.09%. At 4K GQA128, writes from helper kernels fell from 262.84 to 89.45 MiB, and exposed helper time from 9.51% to 8.74%. The separate device memsets for the split KV gradients still run on that workload. The paired timing runs establish the training gains. [Published profiles](fa4_workload_profiles_5070.md) · [Paired runs, candidate patches and raw profiles](fa4_ordinary_5070/midrange_scratch_experiments.tar.gz)

## Candidate selection

| Candidate | Frozen 2K target | Rectangular neighbor | Decision |
|---|---:|---:|---|
| Smaller D64 backward tile, 16 queries × 64 keys | 0.937× | 0.878× | Rejected. The new grid also split KV-head work and introduced two more gradient conversions. |
| Earlier dV computation on MHA128 | 0.990× | 0.964× | Rejected. The compiled schedule retained the same register and static spill counts. |
| Direct dQ write on GQA64 where exactly one causal panel contributes | 1.035× | 1.011× | Passed numerics. Compression produced a larger full-training gain with the existing main kernel. |

The selected GQA64 integration ran 1.084× faster than the published graph with independently rotated key lengths. At 4K, the same rectangular comparison reached 1.011×. The MHA128 compression screen measured 1.016× on its rectangular neighbor. Clock-normalized ratios on these neighbors were 1.079×, 1.020× and 1.061× respectively. Laptop clocks fluctuated during the short exploratory blocks. The frozen-case confirmations used eight reversed timing pairs per block, recorded CUDA-event times and per-SM clocks, and required proof of a real aligned compressed allocation during capture. The 5060 Laptop had other GPU activity and was left available to that workload.

## Reproduction

From an environment with the supported Torch/CUDA stack and the pinned upstream FA4 checkout, run the supplemental benchmark with the following command.

```bash
python benchmarks/bench_rtx_fa4.py --suite midrange --phase training --rtx-source . \
  --fa4-source "$FA4_SOURCE" --pairs 3 --replays 32 --order-seed 2759 --output midrange.json
```

The [experiment bundle](fa4_ordinary_5070/midrange_scratch_experiments.tar.gz) includes paired drivers, exact patches, raw SM-clock and elapsed-time blocks, and the Torch test reports. Each reference run verifies backend symbols, operand hashes and the independent FP32 oracle on O, dQ, dK and dV.

The 5070 passed all 82 GPU attention tests on Torch 2.15.0 and all 15 focused scratch and causal-stripe tests on Torch 2.14.1. There were no GPU skips. The tests cover selected and forced-fallback allocation, changed and empty segments, fully masked query prefixes, poisoned outputs and gradients, and CUDA graph replay.
