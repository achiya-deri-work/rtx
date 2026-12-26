# Does Hadamard rotation depend on the NVFP4 scale policy?

[Design](protocol.md) · [Seed results](endpoints.csv) · [Means](summary.csv) · [Paired comparisons](paired.csv) · [Rotation interactions](effects.csv) · [Training curves](trajectory.csv)

**Keep the original 4/6 projection policy.** We found no reliable evidence that 4/6 prevents Hadamard from helping. The best mean among the single-product NVFP4 variants used RHT128 with 4/6, but its final win came from one seed. MS-EDEN with stochastic scales benefited more from rotation than 4/6 did, starting from a worse unrotated baseline. It still missed both the native final and late 4/6 means.

| Projection policy | Loss | Accuracy | Late loss | Common BF16 loss | Relative L2 | Forward cost |
|---|---:|---:|---:|---:|---:|---:|
| Original 4/6 | 0.83544 | 74.475% | 0.80150 | 0.83132 | 9.67% | 1.00× |
| RHT128 + 4/6 | 0.83417 | 74.514% | 0.80082 | 0.82956 | 9.63% | 1.05× |
| EDEN nearest | 0.83630 | 74.474% | 0.80280 | 0.83138 | 10.37% | 1.04× |
| RHT128 + EDEN nearest | 0.83710 | 74.454% | 0.80278 | 0.83158 | 10.29% | 1.07× |
| EDEN stochastic | 0.83899 | 74.377% | 0.80495 | 0.83326 | 10.82% | 1.05–1.06× |
| RHT128 + EDEN stochastic | 0.83576 | 74.452% | 0.80269 | 0.83119 | 10.73% | 1.09–1.10× |
| MXFP8 reference | 0.83033 | 74.701% | 0.79592 | 0.82774 | 2.96% | 1.34–1.36× |
| Correct errors on V + O | 0.83080 | 74.664% | 0.79615 | 0.82786 | 7.71% | 2.51–2.53× |
| Correct all projections | 0.82952 | 74.720% | 0.79589 | 0.82728 | 1.04% | 2.97–3.01× |

Quality columns average four seeds. The V + O results come from the [projection selection study](../forward_correction/selective/README.md). The [relative L2 and gain measurements](distortion.csv) use the mean of two fixed-input probes from trained checkpoints. [Forward cost](timing.csv) is elapsed time relative to ordinary NVFP4, lower is better. It covers dynamic QKV and O projections for all six layers. See [GPU 0](probe0.json) and [GPU 1](probe1.json) for per-layer data and timings.

### What the interaction shows

- With 4/6, adding rotation changed final loss by +0.00017, −0.00867, +0.00299 and +0.00043 across seeds. Excluding seed 712 reverses the mean. Two seeds improved on the late window.
- With nearest EDEN the rotation effect was +0.00079 at the endpoint and −0.00002 late. With stochastic EDEN the effect was −0.00323 at the endpoint and −0.00226 late. Stochastic EDEN without rotation lost every seed to ordinary 4/6.
- The difference between the stochastic EDEN and 4/6 rotation effects was −0.00196 at the endpoint (descriptive 95% interval −0.00510 to +0.00119) and −0.00158 late (−0.00571 to +0.00256). The two nearest EDEN interaction intervals also include zero. These experiments use a static 128-channel rotation. The [16-channel sign experiment](../rotation/README.md) used a separate cohort.

On trained inputs the average signed projection gain error moved from −0.586% with ordinary 4/6 to +0.018% with rotated stochastic EDEN. Relative L2 error rose from 9.67% to 10.73%. This is evidence that the correction reduces gain bias on these samples while leaving more total error. It does not establish the cause of the learning gap. The three-product method is a diagnostic quality reference. Even the selective V + O correction costs substantially more than the measured MXFP8 forward.

## A single NVFP4 product

The [CuTe packer](../../../../benchmarks/muon_hadamard_pack.py) processes a 16-channel block per lane. Eight neighboring lanes implement the 128-point Walsh–Hadamard transform with a shared Rademacher sign vector for activation and weight. Transformed values stay in registers. The identity condition skips both signs and rotation. Each training projection has its own fixed sign vector.

The scale choice changes the objective. Ordinary 4/6 selects the lower squared error of two candidate reconstructions. The MS-EDEN variant computes a provisional quantized vector and corrects its projection along the input. For the normalized 16-vector z and E2M1 codes q, the correction factor is ⟨z,z⟩ / ⟨z,q⟩. This preserves the dot product with z in ideal arithmetic before the scale is rounded. It does not guarantee a smaller reconstruction error or an unbiased product. A zero block stays zero.

This experiment retains the original fixed outer factors and the BF16 intermediate rounding of the corrected scale. The scale stays local through its final E4M3 conversion. There is no second operand pass, decoded tensor in global memory or extra GEMM. This differs from the dynamic tensor-wide maximum in the gradient estimator. Stochastic rounding uses Philox inside the packer and a fresh key per layer, projection and step. Each validation pass uses the fixed evaluation key per projection. The recorded stochastic native scores therefore condition on one evaluation key schedule.

The [training script](../../../../benchmarks/train_muon_hadamard.py) checks both RMS prenorm sites and QK RMSNorm. Training uses RoPE, BF16 attention, NVFP4 SiTU, no sink, 4,096 targets per update and five-iteration Muon on independent hidden matrices with AdamW elsewhere. All NVFP4 variants retain the same stochastic direct backward using the original BF16 tensors. The MXFP8 projection reference changes both passes. Each of four seeds covers the same 12,288,000 targets and evaluates on the same disjoint 65,536 targets every 100 updates. The common BF16 readout replaces forward arithmetic in projections and SiTU. Late loss averages steps 2,600 through 3,000.

The [tests](../../../../tests/test_muon_hadamard_pack.py) compare decoded operands with an independent PyTorch FP4 grid and Philox implementation. They cover identity, RHT16 and RHT128 with the three scale policies, including all-zero rows and outliers. The 16-point 4/6 control is also checked against the [earlier packer](../rotation/README.md). Fullgraph checks use fixed incoming gradients and compare dX, dW and RNG progression with the original NVFP4 backward.

## Reproduce

Reuse the [archived controls](../forward_correction/README.md). On the same two HOME RTX 5090s run one shard per device. Use the default output directory to check existing runs or a new output directory to train from scratch. All scripts expect the repository root as working directory.

```bash
out=$(mktemp -d)
for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m benchmarks.train_muon_hadamard --root "$out" --shard "$g" &
done
wait
python -m benchmarks.report_muon_hadamard --root "$out"
```

The [audit](../../../../benchmarks/report_muon_hadamard.py) checks the deterministic replay controls, optimizer and data identity, source fingerprints, board assignments, final training RNG and checkpoint cadence. The earlier [frozen margins](../duration/margins.json) are descriptive. Four shared seeds with multiple comparisons have limited power.

## Trained input probe

The [projection probe](../../../../benchmarks/probe_muon_hadamard.py) reads the [verified step 2,800 snapshots](../updates/snapshots.csv) for seeds 711 and 712 and checks both original held-out scores. It collects the twelve projection input and weight pairs from the first validation batch of the original NVFP4 model. Every variant gets the same tensors. The stochastic variant reuses the evaluation key. Relative L2 is the square root of total squared error over total squared FP32 projection output. Gain error is the inner product of error with reference divided by squared reference norm.

The timed unit is one replay of all twelve forward projections, including dynamic operand packing, from fixed inputs. It excludes attention, SiTU, backward, optimizer, initialization and extra key scheduling. Each sample averages 24 replays. The four groups use ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four seconds between groups. GPU 1 reverses the labels. Report cost as median candidate-to-control group time ratio. Each comparison has its own unrotated NVFP4 4/6 control. All kernels use the training study schedules in compiled forward evaluation. The MXFP8 row uses training schedule 1. The comparison estimates the cost of these implementations. It does not measure the best possible tuned speed for each policy.

With the verified snapshot directory in `snapshots`, rerun the probe separately after training. Snapshots are local training artifacts. They are not included with the report.

```bash
for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m benchmarks.probe_muon_hadamard "$snapshots" "$out/probe$g.json" --seed "$((711+g))" &
done
wait
python -m benchmarks.report_muon_hadamard --root "$out" --timing
```

## Does the extra scale choice still help after rotation?

The [direct scale comparison](../../../../benchmarks/probe_hadamard_six.py) isolates 4/6 from MS-EDEN. It uses the same first validation batch from two step-2,800 checkpoints, all twelve projections per model and one static shared sign pattern per projection. For each 16-value block, compare using the maximum magnitude divided by six with allowing a second candidate divided by four. Both choices use the same fixed outer scale, E4M3 rounding and E2M1 grid.

| Basis | Activation blocks choosing /4 | Weight blocks choosing /4 | /6 only L2 | 4/6 L2 | Relative error reduction |
|---|---:|---:|---:|---:|---:|
| Original | 45.34% | 45.33% | 10.591% | 9.668% | 8.72% |
| RHT128 | 45.06% | 45.28% | 10.529% | 9.633% | 8.51% |

Rotation barely changed how often the alternative scale won. That also held separately for QKV and O. Relative error fell by 8.50% and 8.77% respectively when adding the /4 choice after rotation. The gain from rotation itself was much smaller. It reduced the 4/6 relative L2 by only 0.034 percentage points overall.

These are decoded FP32 products compared with original FP32 products, pooled by squared output norm. They isolate operand distortion and exclude GEMM accumulator and BF16 output rounding. Each basis covers 3,145,728 activation blocks and 786,432 weight blocks. They are correlated samples from [seed 711](six711.csv) and [seed 712](six712.csv). This test does not measure the training effect of dropping /4.

To reproduce, run the following on the same snapshots as the projection probe.

```bash
for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m benchmarks.probe_hadamard_six "$snapshots" --seed "$((711+g))" --out "$out" &
done
wait
```

The independent E2M1 grid reference agreed with the CuTe packer on all 7,864,320 decoded blocks across both bases. Reproducing the pairwise sum order resolved five mismatches. The last one involved a block maximum of 1.7812498807907104. Multiplying by a rounded reciprocal of six can land on an E4M3 midpoint. Explicit FP32 division selected the same lower scale as the kernel. The [regression test](../../../../tests/test_muon_mixed_forward.py) checks this boundary.

The [mixed forward experiment](../forward_correction/mixed/README.md) tests a separate way to spend precision without correction products.
