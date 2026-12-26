# Longer 8K Muon comparison

This extends the [matched batch study](../README.md). Keep the four paired seeds, per-head layout, three hidden linear precision recipes, fixed token order, 150-step warmup and constant 0.0003 peak LR. Require the parameters, RNG and every logged training and validation metric at the end of the original 1,500 steps to match. Recreate these trajectories because the original runs stored hashes and measurements only. Keep the same model, optimizer, RNG stream and captured training graph alive for the additional updates.

## Comparisons specified before the extended results

- Train MXFP8, NVFP4, and NVFP4 with MXFP8 V/O forward through 4,500 updates of 8,192 byte targets. Keep all three on a common 36,864,000-target prefix.
- Hold out the original final 16 batches of eight sequences. Introduce a second, disjoint readout on the 128 batches immediately preceding those 16. Neither split overlaps the training window. Use the 524,288-target split for the main readout, and retain the original 65,536-target scores for continuity. Disjoint byte offsets do not rule out repeated stories.
- Compare the five-score mean at steps 4,300 to 4,500 on the larger split. Report absolute loss and accuracy, paired differences, native and common BF16 scoring and four-seed intervals. Report the single endpoint separately against the [original quality margins](../../margins.json). Treat these inherited tolerances as a sensitivity test on a different evaluation split. Avoid extrapolating to an untested model or optimizer.
- For projected equal time, multiply each MXFP8 evaluation step by the candidate's already measured per-board [full update speed](../timings.csv) and round to the nearest whole step. Actually train to each of these checkpoints using additional consecutive training tokens. Both candidates therefore run past 4,500. The same calibration applies to both seeds on that board. Do not select a favorable stopping point after seeing the results. Report observed steady training interval lengths separately. These estimates exclude cold setup, validation and differences during warmup.
- Check intermediate steps 1,500, 2,250, 3,000 and 3,750 as well. For equal-data comparisons, require the two NVFP4 arms to use identical stochastic streams. Report failures or divergences. Keep public defaults unchanged.

## Reproduction

Use the [original environment](../../protocol.md), archived batch controls and paired timing evidence. Run each shard once on its assigned board. The worker verifies and skips complete files. Use a separate checkout without horizon JSON files to retrain.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.tail_horizon --shard 0 &
worker=$!
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.tail_horizon --shard 1
wait "$worker"
python -m benchmarks.report_tail_horizon
```

## Secondary checks

After the first two seed groups, add a sensitivity check on the original smaller validation split. Take the five-score means ending at each of 41 reference steps from 2,000 through 4,000, every 50 updates. Interpolate the candidate means at projected equal time, then repeat with the speed ratio multiplied by 0.98 or 1.02. The overlapping windows are descriptive. Use the original four seeds as the replication unit. This check does not replace the directly sampled primary comparison. Regenerate the dashboard with `python -m benchmarks.view_tail_horizon`.
