# Does the revised 16-block NVFP4 recipe beat full MXFP8 at matched quality?

Use the [16-block decoder](../long/protocol.md) on the same 12,288,000 ordered targets. Retain RMS prenorm before both branches, per-head QK RMSNorm, FP32 RoPE tables and math, BF16 attention and residuals, depth-scaled O/down initialization and explicit two-sigma truncation. No sink, post-norm, LayerScale, special last blocks or activation correction. The decoder now rebuilds its tables when casting an existing model. Training constructs it directly at its final precision. Use seed 713 and 715 on HOME GPU 0 and 714 and 716 on GPU 1. Start each arm from the same BF16 weights and FP32 masters. The stochastic quantization streams differ by numerical recipe. Keep token order, optimizer, evaluation targets and initial common BF16 readout fixed.

| Arm | QKV and O | SiTU gate/up and down |
|---|---|---|
| mx | MXFP8 | MXFP8 |
| pre | NVFP4 | NVFP4 |
| nv_proj | NVFP4 | MXFP8 |
| nv_situ | MXFP8 | NVFP4 |

Both columns designate forward and backward. The control uses MXFP8 linear schedule 1 with vector-quad backward, and the saved SiTU implementation with a 128×64 gate, BF16 preactivations and packed MXFP8 gated product. NVFP4 uses forward 4/6, direct stochastic projection backward and SiTU RHT16 with MS-EDEN. Keep the same fixed schedules throughout. No first-hit searches, BF16 dW fallback or precision-dependent hyperparameters. Keep five Muon iterations with Nesterov on seven logical matrices per block, including separate Q/K/V and gate/up, AdamW on the other parameters, and global clipping at 1. The main comparison is pre versus mx. The crossed arms are diagnostic.

## Before comparing

The decoder stores nonpersistent FP32 cosine and sine buffers. A module conversion that replaces a table regenerates both from positions, head width and theta on the destination device. Restoring only the dtype of a BF16 table loses phase information. The rotation uses FP32 products and sums, then rounds the rotated Q and K to the activation dtype. No tables are rebuilt in the forward path.

Run `python -m pytest -q tests/test_decoder_model.py -k rope` to compare the actual values to fresh FP32 tables, including a 32,768-position repeated cast, materialization from meta and a simultaneous device and dtype move. Check the `prior_reproduced` flags for seeds 713 and 714 in the pure NVFP4 reruns. These training models construct the buffers at the final device, so identical trajectories are expected.

Use the MXFP8 sample standard deviations across four seeds at update 3,000 as separate endpoint margins for loss and accuracy. Freeze control file hashes and margins before the new candidate runs. Apply the earlier paired one-sided 95% Student t limits with three degrees of freedom and multiplier 2.353363. Require the upper loss limit to fall below the loss margin and the lower accuracy limit to exceed the negative accuracy margin. Also report mean validation at steps 2,600–3,000 and common BF16 scores. The prior two NVFP4 runs were already known. This is an exploratory screen, with limited evidence for equivalence and no multiplicity correction. Do not expand the margins after observing candidates.

## Timing

Compare full CUDA Graph updates 401–496 of matched trajectories on both boards. Measure 16 six-update samples per recipe per board. Use ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second pauses and reversed labels on GPU 1. A 2% change is the screening threshold. Verify native and common evaluation at steps 400 and 500 and metrics across the complete 100 updates. Each arm has independent state and random stream. Measure phases in a separate instrumented capture. Compare all 18 additional steps to uninstrumented replay, requiring identical scores, visible parameters, master weights, Muon momentum, AdamW state and RNG. Exclude the first two phase measurements.

Freeze loss targets at 0.86, 0.84, 0.82, 0.80 and 0.78 as in the previous run. Use the first five-evaluation window crossing each threshold. Model time from the paired steady-state rates on each board. For an equal-time estimate end both curves at the time the faster model reaches 3,000 steps, interpolating between adjacent five-evaluation averages for the slower arm. These projections exclude data staging, search, graph setup, validation and the higher cost of warmup. Also retain the observed training intervals and absolute job time. Never use an unpaired raw rate to claim a speedup.

## Reproduction on HOME

Use the [tail environment and data](../protocol.md). Source identity includes the FP32 RoPE regeneration change. Reuse the archived control paths in `../long` for checking the old NVFP4 trajectories. The phase timer uses the GPU benchmarking skill's `paired_bench.py` helper, configurable through `--helper`. Running the report and rebuilding the dashboard from the archived data require no device. Use a fresh directory for new runs.

```bash
set -e
out=$(mktemp -d)
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4
run_pair() {
  local action=$1
  local pids=()
  for g in 0 1; do
    (
      export CUDA_VISIBLE_DEVICES=$g
      if [ "$action" = timing ]; then
        python -m benchmarks.profile_tail_precision --root "$out" --seed "$((713+g))"
      else
        python -m benchmarks.tail_precision --root "$out" --shard "$g" --arms "$action"
      fi
    ) &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
}
python -m pytest -q tests/test_tail_precision.py
run_pair mx
python -m benchmarks.tail_margins --root "$out"
run_pair pre
run_pair timing
python -m benchmarks.report_tail_precision --root "$out"
python -m benchmarks.view_tail_precision --root "$out"
```

Each training worker records complete curves and reference hashes. For seeds 713 and 714 it also checks whether every training statistic, every evaluation, the final visible parameters and the CUDA RNG exactly reproduce the earlier NVFP4 controls. The original runs used identical table generation at construction, without a module-wide BF16 cast. Only wall times are excluded from the comparison of their training and validation records.

**Stopping-time sensitivity.** As a secondary diagnostic, evaluate the same matched-time estimate at eleven budgets ending when the faster arm completes 2,000, 2,100, …, 3,000 steps. Retain the mean, minimum, maximum and number of lower-loss time points for each seed. The windows overlap. Use them to inspect whether a different data position changes the conclusion, without treating them as additional trials.

## Crossed follow-up

For attribution, add the two remaining precision combinations under the same training worker. Preserve the eight pure runs and compare all four cells at each seed. In the same environment, with the same output directory and frozen margins, run the following after the original comparison.

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.tail_precision --shard 0 --arms nv_proj nv_situ --root "$out" &
pid0=$!
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.tail_precision --shard 1 --arms nv_situ nv_proj --root "$out" &
pid1=$!
wait "$pid0"
wait "$pid1"
python -m benchmarks.report_tail_cross --root "$out"
```

For each metric, the interaction is the joint change minus the sum of the two changes made separately from MXFP8. Attribute half the interaction to each family, equivalent to averaging its marginal effect across the two possible orders of switching precision. These are descriptive contributions to the observed difference. They are not an estimate of the effect of any individual operation. Only the pure runs participate in the primary interleaved timing study.

## Timing the crossed arms

Compare each mixed recipe directly with the pure MXFP8 arm, using the same capture, verification, interleaving, and post-checks as above. Reverse the order of recipe pairs across devices. Require the MXFP8 optimizer-state digests to match across independent pairs on a board.

```bash
for g in 0 1; do
  (
    export CUDA_VISIBLE_DEVICES=$g
    arms=(nv_proj nv_situ)
    if [ "$g" = 1 ]; then arms=(nv_situ nv_proj); fi
    for arm in "${arms[@]}"; do
      python -m benchmarks.profile_tail_precision --root "$out" --seed "$((713+g))" --arm "$arm"
    done
  ) &
done
wait
python -m benchmarks.report_tail_precision --root "$out" --arms pre nv_proj nv_situ
python -m benchmarks.view_tail_precision --root "$out"
```

## Changing precision at the learning-rate boundary

The larger difference during the first 500 steps motivates a separate hybrid. Use full MXFP8 for updates 1–300. Immediately after the last warmup update, replace the forward and backward implementations of both projections and SiTU with the same NVFP4 choices as the pure run. The switch coincides with an existing change of training graph. Rebuild the validation graphs because they would otherwise continue evaluating the original arithmetic. Preserve the original optimizer, momentum, parameter objects and token stream. Require the first four evaluations and all three warmup training intervals to match the pure MXFP8 trajectory exactly. Evaluate the same weights under NVFP4 and common BF16 at the transition, checking that parameters, optimizer and RNG are unchanged.

The primary comparison is late loss versus the pure NVFP4 run. Compare to full MXFP8 separately using the original frozen endpoint limits. Record actual worker duration including checks and recapture. The projected update-only time uses 300 MXFP8 steps and 2,700 NVFP4 steps at the corresponding board's paired steady rates. This projection excludes the conversion check and startup. This arm cannot qualify a pure NVFP4 speed target. Report the rate for steps 401–3,000 across the three schedules to leave out the transition interval.

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.tail_mx_warmup --shard 0 --root "$out" &
pid0=$!
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.tail_mx_warmup --shard 1 --root "$out" &
pid1=$!
wait "$pid0"
wait "$pid1"
python -m benchmarks.report_tail_warmup --root "$out"
```
