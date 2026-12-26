# Forward quantization error and Muon training

[Design and formulas](protocol.md) · [Means](summary.csv) · [Paired differences](paired.csv) · [By seed](endpoints.csv) · [Factorial effects](factorial.csv) · [Trajectories](trajectory.csv)

**Correcting both operands recovered the average gap to MXFP8 projections.** Compared with ordinary NVFP4, final native loss fell by 0.00592 and accuracy rose by 0.245 percentage points. All four seeds improved both metrics. Common BF16 loss also improved on every seed, by 0.00404 on average. The benefit persisted across the final five evaluations.

| QKV and O forward | Native loss | Accuracy | Common BF16 loss | Late native loss | Late BF16 loss | Lower native loss vs NVFP4 |
|---|---:|---:|---:|---:|---:|---:|
| MXFP8 reference | 0.83033 | 74.701% | 0.82774 | 0.79592 | 0.79279 | 4/4 |
| NVFP4 control | 0.83544 | 74.475% | 0.83132 | 0.80150 | 0.79660 | — |
| Row norm | 0.83620 | 74.509% | 0.83120 | 0.80311 | 0.79791 | 2/4 |
| Block mean | 0.83520 | 74.518% | 0.83097 | 0.80151 | 0.79613 | 2/4 |
| Activation error | 0.83422 | 74.524% | 0.83140 | 0.79958 | 0.79580 | 2/4 |
| Weight error | 0.83323 | 74.540% | 0.82928 | 0.79919 | 0.79433 | 3/4 |
| **Both errors** | **0.82952** | **74.720%** | **0.82728** | **0.79589** | **0.79294** | **4/4** |

![Individual paired changes and means for each correction](paired.svg)

**The comparison with MXFP8 remains uncertain.** Correcting both beat MXFP8 on two of four final losses. The mean difference was −0.00081 and the late difference was −0.00003. The upper one-sided 95% limit was +0.00336, outside the prior +0.00166 loss margin. The lower accuracy limit of −0.061 percentage points cleared the −0.121 margin. These limits describe a small shared-seed study with multiple interventions. They do not establish equivalence.

## How much did each operand matter?

Correcting X alone reduced mean final loss by 0.00122. Correcting W alone reduced it by 0.00221. Together they recovered a further 0.00249 beyond the sum. Averaging marginal effects across the two orders of adding the terms attributes 0.00246 to X and 0.00346 to W. In the late window these contributions were 0.00261 and 0.00300. The interaction describes the training outcomes. It does not identify a unique mechanism.

The [projection selection study](selective/README.md) found that correcting V and O together retained 95% of the late validation benefit, while V alone had little final impact. [Compare seeds and windows](selective/index.html). The extra products are a quality reference. No public defaults changed.

## What changed

Each intervention changes the **forward value of QKV and O** in all six layers. The baseline uses NVFP4 4/6 packing. Gain restores each activation and weight row norm. Mean replaces the contribution of the constant direction within each 16-channel block using two narrow BF16 products. The other three arms represent the error of the first quantization with another NVFP4 operand. The two-sided version computes three NVFP4 products in total, leaving out the product of the two small errors.

The decoder has 18.23M parameters, width 512 and causal BF16 attention with RoPE. Every arm uses RMSNorm before attention and before SiTU, QK RMSNorm, no attention sink and NVFP4 SiTU. The MXFP8 reference changes both passes of QKV and O to MXFP8. All NVFP4 variants use the same direct MS-EDEN backward on the original BF16 inputs and weights. At fixed inputs and incoming gradient, eager and fullgraph tests verify identical local gradients and RNG advancement. During training, changing the forward value changes downstream gradients.

Each seed uses the same ordered TinyStories data and initialization. The 3,000 updates process 12,288,000 targets per run. The native and common BF16 evaluations use 65,536 disjoint held-out targets every 100 updates. Common evaluation replaces the forward arithmetic of the projections and SiTU with BF16. Improvements there indicate a change in the learned weights. The last five evaluations span steps 2,600 through 3,000.

The 20 new runs use the [verified grouped D512 Muon update](../grouped_muon/README.md). The eight archived deterministic replay controls use stock five-iteration Muon. The audit checks control hashes against the [original study](../updates/endpoints.csv), input hashes, initial common validation, optimizer recipe, board assignment, evaluation cadence, and final RNG state against the matching NVFP4 control. The activation-only arm is a follow-up. GPU jobs overlapped during part of the study, so elapsed times in these records are unsuitable for performance comparisons.

## Reproduce

The report reads archived controls for [711 and 712](../muon_replay/replay/) and [713 and 714](controls/replay/). The training commands below use a new directory to preserve the recorded runs. The dataset path is `training_data/tinystories-train-00000.byte_tokens.npy`. Run one shard on each original HOME 5090 with the same Torch 2.15.0+cu132 environment.

```bash
root=docs/nvfp4_goal/projection_direct/forward_correction
out=$(mktemp -d)
cp -r "$root/controls" "$out/"
for g in 0 1; do
  (
    export CUDA_VISIBLE_DEVICES="$g" CUBLAS_WORKSPACE_CONFIG=:4096:8
    python -m benchmarks.train_muon_forward --root "$out" --shard "$g" &&
      python -m benchmarks.muon_activation_correction --root "$out" --shard "$g"
  ) &
done
wait
python -m benchmarks.report_muon_forward --root "$out"
```

[Correction code](../../../../benchmarks/muon_forward_correction.py) · [Activation-only follow-up](../../../../benchmarks/muon_activation_correction.py) · [Training](../../../../benchmarks/train_muon_forward.py) · [Tests](../../../../tests/test_muon_forward_correction.py)
