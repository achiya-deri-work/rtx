# Muon projections at 3,000 steps

[Full Muon update replay](../muon_replay/README.md) gave stochastic NVFP4 projections a 2.8% throughput advantage over replayed MXFP8 in the interleaved D512 test on each 5090. Both models used NVFP4 SiTU and BF16 attention. The optimizer consumed about 56% of replay time.

**Keep stochastic rounding and the original 4/6 fit for now.** The forward refit with nearest rounding improved loss by 0.00158 relative to stochastic NVFP4 at step 600. By step 3,000 it trailed by 0.00346. MXFP8 finished ahead of both variants on all four initializations. The [short-run result](../scales.md) did not hold up.

[Protocol](protocol.md) · [Frozen margins](margins.json) · [Means and limits](summary.csv) · [Seed pairs](pairs.csv) · [Checkpoints](trajectory.csv) · [Factorial](factorial.csv)

## Controlled comparison

The 18.23M decoder saw 12,288,000 TinyStories byte targets per run and 65,536 held-out targets per evaluation. Only QKV and O projection arithmetic changes. BF16 attention and the NVFP4 SiTU feed-forward layers remain fixed. Four initialization seeds share the same token stream. Two seeds ran on each HOME RTX 5090. All arms for each seed used the same GPU, logical Muon matrix boundaries, AdamW settings for remaining weights, gradient clipping, initial weights, evaluation split and training schedule. Removing draws changes later random numbers. Native evaluation uses each training forward policy. Common evaluation uses BF16 to read out the learned weights.

| Projection arithmetic | Step 600 loss | Final loss | Accuracy | BF16 loss | k targets/s | Peak GiB | Steps clipped |
|---|---:|---:|---:|---:|---:|---:|---:|
| MXFP8 | 0.99783 | 0.82680 | 74.780% | 0.82386 | 334.2 | 0.858 | 80.8% |
| NVFP4 stochastic | 1.01150 | 0.83312 | 74.609% | 0.82795 | 295.4 | 0.826 | 76.7% |
| NVFP4 refit + nearest | 1.00992 | 0.83658 | 74.482% | 0.83146 | 294.5 | 0.826 | 79.9% |

At steps 2,600–3,000 the mean paired loss gaps to MXFP8 were +0.00605 and +0.01004. The common final readout gaps were +0.00408 and +0.00760. A change in validation arithmetic alone cannot explain these differences. The upper one-sided loss limits were +0.00913 and +0.01473 versus the frozen +0.00166 margin. Lower accuracy limits were −0.282 and −0.501 percentage points versus −0.121. Both comparisons missed both limits. The sample of seeds is small and the margin estimates are noisy.

Rates are means of per-run steady throughput over steps 101–3,000. They include optimizer time and exclude evaluation. Peak memory is the mean of per-run peak allocations over those intervals. These ordinary compiled training runs did not reproduce the isolated projection speedup. The equal-time interpolation in the CSV compares different segments of the training stream. The final validation values fluctuate enough to reverse that comparison, so use the paired fixed-data results for learning quality.

![Validation loss difference over training](loss.svg)

## Isolating the two changes

After the primary comparison, eight additional runs completed the four NVFP4 combinations. Each used identical initial weights, optimizer, data and forward evaluation as its corresponding control. Rows that use nearest rounding omit the unused draws. The following comparisons are exploratory.

| Forward | Backward scale rounding | Native loss | Accuracy | BF16 loss | Last five mean loss gap to MXFP8 |
|---|---|---:|---:|---:|---:|
| Original 4/6 | Stochastic | 0.83312 | 74.609% | 0.82795 | +0.00605 |
| Refit | Stochastic | 0.83586 | 74.483% | 0.83130 | +0.00724 |
| Original 4/6 | Nearest | 0.83646 | 74.420% | 0.83150 | +0.00786 |
| Refit | Nearest | 0.83658 | 74.482% | 0.83146 | +0.01004 |

Against the original NVFP4 control, changing only the fit cost 0.00275 loss and changing only the rounding policy cost 0.00334. The fit was worse on two of four seeds and nearest rounding on three of four. The combined penalty was 0.00346. All 20 trajectories had finite recorded metrics, including optimizer intervals. All 16 NVFP4 runs finished behind their paired MXFP8 controls. This evidence is specific to this architecture, data and budget.

Across the NVFP4 checkpoints, the largest measured QKV input magnitude was 5.65625, the largest O input magnitude was 4.03125 and the largest absolute projection weight was 0.30274. Those peaks are below the 4-grid limits of 14 for X and 1.75 for W. The range probes cover validation batches and sampled weights. They cannot exclude transient training outliers.

## Reproduce

Use idle SM120 boards. Run both controls before freezing margins. Each trial command verifies the control records. The ablation reuses those controls and checks the two native forward pairs at initialization. The hashes cover the training sources and schedule. Existing incomplete artifacts are rejected.

```bash
out=$(mktemp -d)
for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g python -m benchmarks.direct_scale_duration "$out" control --shard "$g" &
done
wait
python -m benchmarks.direct_scale_duration "$out" freeze
for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g python -m benchmarks.direct_scale_duration "$out" trial --shard "$g" &
done
wait
python -m benchmarks.report_direct_scale_duration "$out"
for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g python -m benchmarks.direct_scale_ablation "$out" --shard "$g" &
done
wait
python -m benchmarks.direct_scale_ablation "$out" --report
python -m benchmarks.plot_direct_duration "$out"
```
