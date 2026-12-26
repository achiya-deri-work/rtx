# E128 optimizer packing and final-block evaluation on three new seeds

**Scope.** Attention is causal. The MoE balances over the flattened batch, including later positions. Validation measures next-byte prediction with that information available. [Routing audit and E32 prefix checks](../../../quant_prep/e32_decoder/stack/profile/README.md)

The [per-matrix RMS follow-up](rms/README.md) reuses these Muon controls and normalizes each routed gate, up and down independently. [Compare the curves](rms/index.html).

[Interactive results](index.html) · [Paired bounds](summary.csv) · [Scores](scores.csv) · [Training clocks](timing.csv) · [Time comparison](matched_time.csv) · [Protocol](protocol.md)

**The primary Muon test passed again, narrowly. The adjacent split missed both limits.** Keep the [grouped writer](../banks/README.md) for this experimental recipe. Use native validation for deployment estimates and evaluate all four blocks in MXFP8 when comparing retained model quality. The final-block switch helped on every late comparison but its classification depends on which bytes we score.

The original [discovery study](../restart/README.md) and these three fresh pairs are reported separately. This test covers a four-layer E128 model, 32K tokens per step and two HOME RTX 5090s. There were no nonfinite training records or scale repairs across 18,000 packed updates and 18,000 matched MXFP8 updates.

## Equal data

These are means over three seeds at step 3,000. Loss is in nats per byte. The bounds are relative to the fully MXFP8-trained model evaluated in MXFP8. Muon requires an upper loss bound below +0.009665 and a lower accuracy bound above −0.2942 points. AdamW uses +0.017076 and −0.4799 points.

| Optimizer | Split | MXFP8 blocks at evaluation | Loss | Accuracy | Loss upper | Accuracy lower (pp) | Meets both |
|---|---|---|---:|---:|---:|---:|---|
| Muon | Primary | MXFP8 training control | 0.56524 | 81.892% | — | — | — |
| Muon | Primary | None | 0.57356 | 81.637% | +0.01041 | −0.3218 | No |
| Muon | Primary | Final | 0.57229 | 81.677% | +0.00912 | −0.2870 | Yes |
| Muon | Primary | All | 0.57106 | 81.722% | +0.00774 | −0.2466 | Yes |
| Muon | Adjacent | MXFP8 training control | 0.49633 | 83.922% | — | — | — |
| Muon | Adjacent | None | 0.50604 | 83.596% | +0.01342 | −0.3988 | No |
| Muon | Adjacent | Final | 0.50463 | 83.642% | +0.01172 | −0.3504 | No |
| Muon | Adjacent | All | 0.50293 | 83.701% | +0.00962 | −0.2889 | Yes |
| AdamW | Primary | MXFP8 training control | 0.60470 | 80.732% | — | — | — |
| AdamW | Primary | None | 0.60737 | 80.658% | +0.00392 | −0.1136 | Yes |
| AdamW | Primary | Final | 0.60632 | 80.690% | +0.00298 | −0.0821 | Yes |
| AdamW | Primary | All | 0.60546 | 80.710% | +0.00192 | −0.0732 | Yes |
| AdamW | Adjacent | MXFP8 training control | 0.54150 | 82.551% | — | — | — |
| AdamW | Adjacent | None | 0.54486 | 82.471% | +0.00468 | −0.1731 | Yes |
| AdamW | Adjacent | Final | 0.54380 | 82.494% | +0.00365 | −0.1583 | Yes |
| AdamW | Adjacent | All | 0.54278 | 82.517% | +0.00246 | −0.1391 | Yes |

The final block alone lowered loss and raised accuracy relative to native evaluation in all 60 late observations across the two splits and optimizers. It recovered 50.0–53.2% of the loss improvement from switching all four blocks. These observations reuse the same six trajectories. Even the all-MXFP8 evaluation left a Muon loss gap of +0.00581 on the primary split and +0.00660 on the adjacent one. The shared evaluation format isolates a remaining difference in learned weights. This experiment does not identify which layer or optimizer operation caused it.

## Equal training time

| Optimizer | Mean MXFP8 step | Mean NVFP4 step | Speedup | NVFP4 targets/s | MXFP8 step at NVFP4 step 3,000 | Native loss Δ | Native accuracy Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| AdamW | 35.302 ms | 25.603 ms | 1.379× | 1,279,866 | 2,200 | −0.03036 | +0.926 pp |
| Muon | 37.299 ms | 27.749 ms | 1.344× | 1,180,870 | 2,300 | −0.01449 | +0.405 pp |

Training clocks are descriptive wall times from 87 windows of 100 steps per arm and optimizer, starting at step 101 and excluding validation. The ratio compares full precision recipes. The [separate optimizer-only comparison](../banks/README.md) measured the much smaller incremental gain over fresh NVFP4 packing.

The exploratory time comparison uses the cumulative training GPU clock after the first 12 updates. It rounds MXFP8 up to the next observed checkpoint, giving it 0.64–0.87 extra seconds with AdamW and 2.41–2.51 with Muon at the endpoint. Native NVFP4 won on both loss and accuracy in all 30 late comparisons on the primary split. This comparison uses more training data on the faster path.

## What was held fixed

This [protocol](protocol.md) used fresh initializations and shuffled orders for seeds 721–723. It keeps the original training windows, architecture and primary validation bytes. Each arm consumed 98,304,000 next-byte targets. Each validation split contains 524,288 targets. The adjacent split immediately precedes the primary split. These are two disjoint slices from one corpus. They are not independent model seeds.

Each of the four D768 blocks has 12 attention heads, H128 routed experts with top four of 128, and an H512 shared expert. The 165,584,904-parameter causal decoder uses prenorm, QK normalization, FP32 RoPE tables and a BF16 attention core. Both arms use the same two-sigma initialization bounds, depth scaling, optimizer and data within a pair. The Muon arm uses five iterations and AdamW for the other parameters. Both training recipes use their respective precision for the attention projections and both expert branches, forward and backward.

The NVFP4 arm uses the [grouped optimizer writer](../banks/README.md) on the routed banks, checking the delayed outer scales after every step. Both arms train on their native arithmetic. For alternate evaluation passes the packed model's shared parameters are copied to an MXFP8 model, including routed master weights rounded to BF16. For the final-block policy, the first three blocks use the native attention and MLP modules. Native scores are rechecked after evaluation. Changing evaluation precision cannot alter the optimizer trajectory. It requires access to weights that have not already been reduced to NVFP4 codes.

Only the three paired seeds enter each one-sided 95% bound. Within a seed the late averages cover steps 2,600–3,000 every 100 updates. All decisions use step 3,000 alone. The limits come from the first three MXFP8 control endpoints, preserved before these runs. With only three observations the bounds depend heavily on seed spread and the paired t assumption. Passing these limits does not establish general convergence equivalence or inference speed.

## Reproduction

Use the [same software and byte file](../../method.md). Use an empty directory for new records. The [trainer](../../../../../benchmarks/train_situ_holdout.py) checks the reference device UUID and Torch build. The [report](../../../../../benchmarks/report_situ_holdout.py) accepts the same directory. Omit the directory to rebuild from archived runs. The optional data audit recomputes the three stream hashes per seed from the local corpus.

```bash
set -e
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.train_situ_holdout adamw "$out" &
adam=$!
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.train_situ_holdout muon "$out" &
muon=$!
wait "$adam"
wait "$muon"
CUDA_VISIBLE_DEVICES='' python -P -m benchmarks.report_situ_holdout "$out" --verify-data
CUDA_VISIBLE_DEVICES='' python -P -m benchmarks.plot_situ_holdout "$out"
```

The raw records are [AdamW 721](adamw721.json), [722](adamw722.json), [723](adamw723.json) and [Muon 721](muon721.json), [722](muon722.json), [723](muon723.json). The [training table](trajectory.csv) gives means over each preceding 100 updates and native validation at the end of each window. Raw accuracies and those in the training and score tables are fractions. The summary uses percent for accuracy and percentage points for differences. The timings include both the host and CUDA clocks. The reported p50, p95 and p99 are percentiles across window means. Allocation records measure live changes during construction and additional peak allocation within a window. Neither is a standalone training peak.
