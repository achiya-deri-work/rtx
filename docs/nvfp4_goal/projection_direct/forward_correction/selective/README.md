# Where does correcting projection errors help Muon?

[Interactive comparison](index.html) · [Design](protocol.md) · [Means](summary.csv) · [Paired deltas](paired.csv) · [Seed results](endpoints.csv) · [Marginal effects and interactions](effects.csv) · [Validation curves](trajectory.csv)

**V and O together recovered 95% of the late loss improvement and 78% of the final improvement** from full correction. V alone recovered 20% of the late improvement and essentially none of the final improvement. The joint term for V and O was negative on every seed, averaging −0.00461 final loss and −0.00345 late loss across QK on and off. This supports testing a higher precision path through V and O together. It does not establish that either projection can be changed independently with the same benefit.

| Corrected projections | Forward GEMM work | Final loss | Accuracy | Late loss | Final BF16 loss |
|---|---:|---:|---:|---:|---:|
| MXFP8 reference | — | 0.83033 | 74.701% | 0.79592 | 0.82774 |
| None | 1.0× | 0.83544 | 74.475% | 0.80150 | 0.83132 |
| V | 1.5× | 0.83545 | 74.490% | 0.80040 | 0.83113 |
| O | 1.5× | 0.83503 | 74.567% | 0.80081 | 0.83071 |
| QK | 2.0× | 0.83417 | 74.553% | 0.80056 | 0.82970 |
| **V + O** | **2.0×** | **0.83080** | **74.664%** | **0.79615** | **0.82786** |
| QKV | 2.5× | 0.83490 | 74.527% | 0.80000 | 0.83166 |
| QK + O | 2.5× | 0.83377 | 74.517% | 0.79980 | 0.83105 |
| QKV + O | 3.0× | 0.82952 | 74.720% | 0.79589 | 0.82728 |

V + O improved final and late loss on all four seeds versus ordinary NVFP4. Seed 714 improved final loss by only 0.000057. Against MXFP8 it won two final losses and two late losses. Its one-sided 95% loss limit was +0.00473 and lower accuracy limit was −0.154 percentage points. Both miss the earlier quality margins. Keep these interventions as diagnostics. GEMM work counts matrix arithmetic on the forward projections only. It excludes packing and all other model work.

The 24 new runs add the six intermediate combinations to the [original controls](../README.md). Each follows the deterministic 3,000-step D512 training recipe. QK RMSNorm, RMS prenorm, RoPE, BF16 attention and NVFP4 SiTU are fixed. Late loss averages the last five evaluations. The common BF16 metric evaluates learned weights with BF16 projections and SiTU. All corrected cases use the same direct backward as the NVFP4 baseline. The [implementation](../../../../../benchmarks/muon_selective_correction.py) only computes the two extra products on selected rows. [Tests](../../../../../tests/test_muon_selective_correction.py) check fullgraph and eager equivalence to the corresponding rows of uncorrected and fully corrected projections and compare gradients and RNG.

## Reproduce

Use the [operand study](../README.md) root with the archived endpoint hashes and controls. For a fresh rerun, copy its controls, both and endpoints.csv to a new directory. Use that directory as the root for both commands. Run each shard on its original HOME GPU with Torch 2.15.0+cu132.

```bash
for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m benchmarks.muon_selective_correction --shard "$g" &
done
wait
python -m benchmarks.report_selective_correction
```
