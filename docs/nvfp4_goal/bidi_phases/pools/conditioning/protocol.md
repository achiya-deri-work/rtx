# Learned conditioning before Sinkhorn

Start from the [four-pool protocol](../protocol.md) and its 3,000-step E128 NVFP4 runs. Each comparison repeats the first 524 optimizer updates on the same training stream. The archived four-pool control must match all 524 loss, accuracy and gradient norm triplets and all five validation pairs exactly. The new runs measure conditioning, not a change to the optimizer, expert arithmetic or gate gradient. None of these changes is enabled by default.

## Mechanism

The [existing router](../../../../../rtx/_routing_reference.py) RMS-normalizes projected tokens and expert vectors separately. Let z denote their dot product divided by the square root of the router dimension. Call the resulting trainable gain g, initialized to one, and the trainable bias b, initialized to zero. The affinity is log sigmoid of g times z plus b. Both parameters receive gradients through five per-sequence Sinkhorn iterations and the softmax over selected log probabilities. The integer scheduler is detached.

The [benchmark](../../../../../benchmarks/train_router_condition.py) replaces z or shifts the starting operating point before log sigmoid. It reuses both trainable parameters for each layer. The relative learning rate and optimizer stay fixed. No load-balancing loss is added. The model sees the task loss and has no direct reward for saving repair rounds.

| Arm | Logit policy |
|---|---|
| base | Existing router |
| rms | Divide each token's logits by sqrt(mean(z²) + 0.01) over experts |
| center | Subtract the mean over experts first, then apply the same RMS scaling |
| expert | Center and RMS-scale each expert across the 512 tokens of each sample |
| sharp | Per-token RMS with effective starting gain 2 |
| soft | Original z with effective starting gain 0.5 |
| offset | Original z with effective starting bias −2 |
| base_one, expert_one | Corresponding policy with one price update in place of three |

The 0.01 floor in normalized units bounds the multiplier at ten, including on zero-initialized inputs. A gain multiplier or bias offset is part of the computation, preserving identical initial model tensors. The expert variant requires bidirectional fixed-length inputs. Its per-sample reduction would expose future tokens in a decoder.

## Evidence

Each independent process holds three compiled training graphs. A five-graph attempt exceeded 32 GB and contributed no timing data. Use the original training environment on HOME GPU 0 for AdamW and GPU 1 for Muon plus AdamW. The controls run on the same GPU as their alternatives. The order reverses on GPU 1. Use a fresh folder beside the archived learning directory.

```bash
export CUDA_VISIBLE_DEVICES="$i" PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3 MAX_JOBS=2
export CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PATH
mkdir -p "$b"
python -P -m benchmarks.train_router_condition "$i" "$b/cond$i.json" --modes rms expert
python -P -m benchmarks.train_router_condition "$i" "$b/csharp$i.json" --modes center sharp
python -P -m benchmarks.train_router_condition "$i" "$b/csoft$i.json" --modes soft offset
python -P -m benchmarks.train_router_condition "$i" "$b/cone$i.json" --modes base_one expert_one
# After both boards finish
for stem in cond csharp csoft cone; do
    python -P -m benchmarks.report_router_condition "$b" --stem "$stem"
done
python -P -m pytest -q tests/test_router_condition.py
```

The benchmark checks quotas at every call. After steps 12, 140, 268, 396 and 524 it records the current hard plan for each of four layers, checks distinct expert IDs and final loads, and replays the price initializer independently on that exact score matrix. The summary averages the four post-warmup snapshots across layers. Surplus sums the positive excess across four pools and 128 experts per layer, out of 131,072 assignments. Each repair round runs in parallel across pools, so the slowest pool determines the round count. Mass is the sum of the selected soft transport entries per token before the gate softmax. Each row targets mass four.

Complete-update timing uses four interleaved groups separated by four seconds, with four windows of 32 updates per arm per group. Each ratio compares the matching group medians. Validation uses the original 16 batches with 78,848 masked targets. This is a short one-seed screen. The larger 128-batch validation at 3,000 steps only applies to the preceding pooling study.

## Longer confirmation

The −2 starting bias improved loss and accuracy under both optimizers in the 524-step screen, so this was the one policy selected for longer training. Use the same environment and directories as above.

```bash
python -P -m benchmarks.train_router_condition "$i" "$b/longbias$i.json" --modes offset --long-run
# After both boards finish
python -P -m benchmarks.report_router_condition "$b" --stem longbias
```

Both arms restart at the same seed. The report checks the entire baseline history, the five early checks and five later checks, the independent validation scores, and both short histories. The late table measures steps 1,001–3,000 with 16 windows of 125 updates each. Its final scores use the additional 128 batches containing 630,784 masked targets. The trajectory records the original 16-batch validation window. The summary file uses the final 16-batch scores, averages all post-warmup routing snapshots, and retains timing for the first 524 steps only. Use the late file for the sustained comparison.

## Combining the bias with one price update

For E128, repeat the full 3,000-step comparison with the signed offset and one price update. The original control uses zero offset and three updates. Each process runs a fresh control. The bias-only experiment uses the same training inputs in separate processes, so use its timing relative to its own control.

For E32, keep the single global quota pool. Compare the original five price updates, one update, and the combination of one update and −2 offset separately for NVFP4 and MXFP8. All six arms retain five per-sample Sinkhorn iterations, concurrent shared compute, the same exact final assignment counts and the v4 residual reduction. NVFP4 uses the [rotary fusion](../../../masked_e32/stack/axes/README.md). Each layer receives the same scalar offset before the sigmoid. The benchmark intercepts the affinity arguments directly to keep the E32 precision and layout policy. It verifies the hard scheduler runs with the requested price count in capture and validation.

```bash
python -P -m benchmarks.train_router_condition "$i" "$b/biasone$i.json" --modes offset_one --long-run
python -P -m benchmarks.train_e32_router_condition "$i" "$b/econd$i.json"
# After both boards finish
python -P -m benchmarks.report_router_condition "$b" --stem biasone
python -P -m benchmarks.report_e32_router_condition "$b" --stem econd
```

The combined E128 arm was trained directly to 3,000 steps and has no separate short reference. E32 is a 524-update test on 16 × 512 tokens. Its validation window has 19,712 masked targets. The E32 report compares all original histories and validation checks against their archived precision controls and checks each new arm uses the same precision schedule.

## Precision comparison under the combined policy

Use the same settings, with the NVFP4 biasone records in the study folder. The benchmark checks all 3,000 NVFP4 history entries and every validation checkpoint against the first combined run. MXFP8 and NVFP4 both apply the identical offset, price count, assignment algorithm and optimizer recipe. Timing compares the two live arms. Resident bytes and peak incremental allocation refer to the setup of an individual arm alongside any previously constructed arm. They do not measure standalone device peak.

```bash
python -P -m benchmarks.train_router_condition "$i" "$b/both$i.json" --matched
# Once both cards finish
python -P -m benchmarks.report_router_condition "$b" --stem both
```

## Three-seed replication

Use the same board assignments and environment as above. Keep the archived seed 741 results. Choose a fresh directory next to `conditioning` for the output. Copy the three archived seed 741 pairs below into it before regenerating the reports. For a complete rerun replace those copies with the corresponding earlier commands. The router training script also reads the archived precision records from the repository so that the 3,000 NVFP4 steps can be checked against an independent execution.

```bash
o=docs/nvfp4_goal/bidi_phases/pools/conditioning
mkdir -p "$b"
cp "$o"/{csoft,biasone,both}{0,1}.json "$b/"
# On each board, i=0 for AdamW and i=1 for Muon plus AdamW
for seed in 742 743; do
    python -P -m benchmarks.train_router_condition "$i" "$b/m${seed}${i}.json" --matched --seed "$seed"
done
for seed in 742 743; do
    python -P -m benchmarks.train_router_condition "$i" "$b/r${seed}${i}.json" --long-run --modes offset_one --seed "$seed"
done
# After both cards finish
python -P -m benchmarks.report_condition_seeds "$b"
```

Seed 742 reverses construction and timing order relative to 741 and 743. The first 1,500 masked input batches and initial weights must match the corresponding archived seed. All 3,000 batches use the same corpus order and a training mask seed of 8,000 plus the model seed. Both validation sets are fixed across runs. Only the larger, disjoint 630,784-target window supplies the final scorecard. Seed variation measures training variability on this corpus. It does not give independent validation samples.

Each precision pair shares the shifted one-price router. The additional common readout for seeds 742 and 743 copies trained NVFP4 parameters into the MXFP8 model, materializing routed weights from the FP32 masters in BF16. It evaluates the same 128 batches, restores all MXFP8 parameters and requires exact restoration of the MXFP8 score. The remaining difference includes all training trajectory effects. The shift in the NVFP4 score measures the impact of changing the evaluation path. Seed 741 has no common readout.

Each router pair holds NVFP4 fixed. The control has three price updates and a zero starting bias. The alternative has one price update and a starting bias of −2. Both learn the gain and bias. The shifted arm must reproduce all 3,000 training triplets, ten validation checks and the final large holdout score in its other execution. Only seed 741 has a third run varying the bias alone. Use the per-arm `recipes` field for the actual number of price updates. The singular `recipe` field describes the original three-price reference.

Timing percentiles summarize 16 window means per arm, each spanning 125 complete updates. The speed ratio is the reciprocal median of four within-group duration ratios. Cumulative training time excludes the first 12 updates, setup, validation and pauses. The layer files report the final effective gain and bias for each model layer. Routing statistics in the seed files are four-layer means at step 3,000. Columns containing `_mean_` also average over the nine validation checkpoints after step 12.
