# Routed SiTU under Muon by forward and backward precision

[Interactive validation curves](index.html) · [Protocol](protocol.md) · [Per-seed effects](effects.csv) · [Means and spread](summary.csv) · [Every validation score](scores.csv)

**Keep NVFP4 forward for now. Investigate the routed backward path first.** At 8K, retaining NVFP4 forward and replacing its backward with the MXFP8 surrogate recovered half the late loss gap and improved late accuracy on all three seeds. Simply raising forward precision with NVFP4 backward worsened late loss on all three seeds. Full MXFP8 remains the best fixed-token quality control.

## Step 1,000

Three-seed means. Loss is in nats per byte. Each path names the precision of routed experts only.

| Forward | Backward | 4K loss | 4K accuracy | 8K loss | 8K accuracy |
|---|---|---:|---:|---:|---:|
| MXFP8 | MXFP8 | 0.95672 | 70.423% | 0.89440 | 72.248% |
| MXFP8 | NVFP4 | 0.96341 | 70.213% | 0.90064 | 72.002% |
| NVFP4 | MXFP8 | 0.96154 | 70.250% | 0.89777 | 72.144% |
| NVFP4 | NVFP4 | 0.96172 | 70.302% | 0.89888 | 72.044% |

At fixed NVFP4 forward, MXFP8 backward improved endpoint loss in two of three seeds per pool. At 4K its average gain was only 0.00018, with a 0.052 percentage point loss in accuracy. At 8K its average gain was 0.00111 and accuracy rose by 0.100 percentage points. Seed 733 lost 0.00525 and 0.00181 in endpoint loss, respectively. This variability argues against replacing the whole backward path by default.

## Late window

The last three checks cover steps 800, 900 and 1,000. The first two rows below hold the opposite direction at NVFP4. Positive numbers in the table represent higher loss.

| Loss difference | 4K | 8K |
|---|---:|---:|
| MXFP8 backward instead of NVFP4 | −0.00164 | −0.00217 |
| MXFP8 forward instead of NVFP4 | +0.00214 | +0.00132 |
| Full NVFP4 minus full MXFP8 | +0.00487 | +0.00436 |

At 8K, native late loss with NVFP4 forward and MXFP8 backward was 0.91869, versus 0.92085 for full NVFP4 and 0.91650 for full MXFP8. Late accuracy rose by 0.051 percentage points with the backward substitution. Evaluating both sets of weights in BF16 also showed a 0.00239 late loss improvement. At 4K the late loss benefit appeared in two of three seeds and accuracy was nearly flat.

Averaging the cost of switching to NVFP4 over both settings of the opposite direction assigns +0.00432 and +0.00392 late loss to backward at 4K and 8K. Forward averages +0.00055 and +0.00044. The backward effect is positive in all six cases and persists in common BF16 evaluation. These averages depend on both paths. Their interaction, the difference between backward penalties under NVFP4 and MXFP8 forward, is −0.00537 at 4K and −0.00351 at 8K. The two penalties cannot be treated as independent.

The [follow-up gradient study](../gradients/README.md) separated the weight gradients used by Muon from input and route gradients. The weight substitution alone recovered nearly as much mean late loss at 8K as replacing all gradients. [Compare both forward settings and the individual gradients](../gradients/index.html).

## What changed

The [original E32 comparison](../README.md) changed forward and backward together. Here we add both mixed paths to complete the four combinations. The 49M decoder has six D512 blocks, top four of 32 H128 experts, and a shared H512 expert. Only routed experts change precision. Shared SiTU and attention projections stay MXFP8, attention stays BF16, and RMS prenorm, QK normalization and FP32 RoPE stay enabled. Routed weights use five-step Muon with Nesterov. All other parameters use AdamW.

Both captured forwards consume the same current weights, input, assignments and probabilities. The arm uses one output for the residual and one backward path for all gradients. For example, NVFP4 forward with MXFP8 backward passes the NVFP4 output to the next layer and uses the incoming derivative with the MXFP8 path's saved operands. That changes the derivative estimate for inputs, weights and route probabilities together. The stochastic rounding stream follows backward. This diagnostic doubles forward work and gives no estimate of production throughput.

The same Muon masters supply both banks. We checked 100 updates of each control on seed 731 at both pool sizes before running mixed paths. Both matched every recorded training loss, accuracy and pre-clip norm. Gradient hashes, route assignments, RNG state and both validation scores also matched at step 100. NVFP4 matched the complete state hash. MXFP8 has a different physical storage layout. Each mixed run matched its forward control's initial prediction metrics and its backward control's RNG progression at every checkpoint.

Seeds 731–733 use the same initialization and data order within each comparison. Training ran for 1,000 updates on TinyStories with sequence length 512, scoring 16 disjoint validation batches every 100 steps. The 4K and 8K pools consumed different numbers of targets and ran on different physical cards. Compare arms within a pool. The common BF16 readout evaluates the same learned weights with the reference projections and expert arithmetic.

## Reproduce

Use the original two HOME devices in the original order, Torch 2.15.0+cu132, CuTe DSL 4.9 and the same local token shard. The driver checks device UUID and source fingerprints before training. Keep caches and existing runs separate from the fresh output directory.

```bash
set -e
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_situ_bound_directions "$out" --tokens 4096 &
pid=$!
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.train_situ_bound_directions "$out" --tokens 8192
wait "$pid"
python -m benchmarks.report_situ_bound_directions "$out" --verify-data
python -m benchmarks.plot_situ_bound_directions "$out"
```

The report also reads the archived compressed logs. Omit the output directory and `--verify-data` to rebuild tables from the archive without the training shard.
