# Mixed forward precision with a single NVFP4 backward

[Design](protocol.md) · [Means](summary.csv) · [Seeds](endpoints.csv) · [Paired changes](paired.csv) · [Interaction](interaction.csv) · [Validation curves](trajectory.csv) · [Timings](timing.csv) · [Equal-time estimates](equal_time_estimates.csv)

**Keep QKV together.** On this D512 decoder, using MXFP8 for every projection forward improved late loss on four of four seeds relative to NVFP4. It added 0.45% and 0.80% to complete replay time. Neither increase clears the 2% timing threshold. Full MXFP8 projections still had the best mean quality. No mixed variant passed both frozen quality margins.

| MXFP8 forward roles | Projection backward | Final loss | Accuracy | Late loss | Common BF16 loss | Projection forward cost | Update cost change, GPU 0 / 1 |
|---|---|---:|---:|---:|---:|---:|---:|
| None | NVFP4 | 0.83544 | 74.475% | 0.80150 | 0.83132 | 1.00× | Reference |
| V | NVFP4 | 0.83402 | 74.518% | 0.79932 | 0.82977 | 1.39× | +0.70% / +0.88% |
| O | NVFP4 | 0.83343 | 74.546% | 0.79922 | 0.82968 | 1.07× | −0.16% / +0.09% |
| V + O | NVFP4 | 0.83384 | 74.556% | 0.79916 | 0.83070 | 1.44–1.46× | +0.76% / +0.61% |
| QKV + O | NVFP4 | 0.83214 | 74.614% | 0.79793 | 0.82950 | 1.34–1.35× | +0.45% / +0.80% |
| QKV + O | MXFP8 | 0.83033 | 74.701% | 0.79592 | 0.82774 | 1.34–1.35× | +3.19% / +3.03% |

![Seed-level differences for each precision choice](paired.svg)

The earlier [V+O correction](../selective/README.md) improved late loss by 0.00534. MXFP8 V+O recovered 44% of that reduction, compared with 43% for O alone. The V/O interaction in late loss was +0.00212, so the joint change helped less than the sum of the individual changes. This differs from the earlier two-error correction. Splitting V out made projection forward more expensive than simply using MXFP8 throughout.

Changing all projection forwards to MXFP8 recovered 64% of the late gap between NVFP4 and MXFP8. With forward fixed, switching backward to MXFP8 improved late loss by 0.00201 on average, with three of four seeds improving. Final loss improved on only two. The one-sided upper loss difference for MXFP8 forward with NVFP4 backward versus full MXFP8 was +0.00799, above the [0.00166 margin](../../duration/margins.json). These results cover this recipe and four seeds. They do not justify changing a default.

## Timing and memory

The [profiler](../../../../../benchmarks/profile_muon_mixed.py) used the same grouped optimizer for every comparison. Each pair followed ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four seconds between groups. GPU 1 reversed the labels. Each of 16 observations per side averaged eight complete updates or 24 replays of the twelve dynamic forward projections. Tables use the median of group median ratios. Raw files include [GPU 0 updates](step0.json), [GPU 1 updates](step1.json), [GPU 0 projections](projection0.json) and [GPU 1 projections](projection1.json).

All twenty update runners matched their recorded mean training loss, mean and maximum gradient norm and clip count over steps 101–200. The five independently advanced NVFP4 controls on each board also matched in state and RNG after timing. The separate projection measurement used the same real operands as the [rotation study](../../hadamard_fit/README.md). All mixed outputs matched their intended reference slices.

The full MXFP8 backward added about 0.20 ms to the instrumented model backward. Changing only the forward products to MXFP8 added about 0.04 ms to the full model forward. Peak allocated memory after the initial 100 steps ranged from 386 to 397 MiB for the mixed variants and 462 to 463 MiB for the archived MXFP8 projection runs. These are individual training logs, with different optimizer grouping in the archived controls. They exclude allocator reservations. They are not a controlled comparison of optimizer memory.

Equal-time estimates interpolate held-out values every 100 steps at a common steady training budget on each GPU. The full MXFP8 arm reaches about 2,907 updates versus 2,979 with NVFP4 backward. The last 100 steps have a large loss swing. The interpolation therefore compares different points in the data stream and exaggerates endpoint differences. Use the matched-token and late comparisons for the quality decision. Timings exclude setup, evaluation and writes. They do not predict ordinary dispatch or speed on larger models.

## What changed

We trained a six-layer, 18.23M-parameter causal byte decoder with 512 hidden channels, RoPE, RMS prenorm before attention and SiTU, QK RMSNorm, BF16 attention and NVFP4 SiTU. Each run used 3,000 updates of 4,096 tokens on TinyStories, scoring the same disjoint 65,536 targets every 100 updates. The 16 new runs reuse the [control trajectories](../README.md) and the [two-error V+O experiment](../selective/README.md). Seeds 711 and 713 ran on HOME 0 and 712 and 714 on HOME 1. The new runs used the [verified grouped Muon implementation](../../grouped_muon/README.md) with independent logical matrices, Nesterov and five Newton–Schulz steps. AdamW updated the other parameters.

The mixed variants change forward products only. They retain the original BF16 activation and weight, one NVFP4 dX reduction over the full QKV width and the same direct stochastic NVFP4 dW. V-only and V+O use separate forward products for QK and V. They pack the same activation in two formats and concatenate the results. O-only leaves QKV intact. All-MX forward uses one MXFP8 QKV product. The MXFP8 control also changes backward. The scripts record the actual policies under `mixed_projection` in the [V](../mix_v/), [O](../mix_o/), [V+O](../mix_vo/) and [all](../mix_all/) runs. The harness uses the fixed projection container for these variants.

The [tests](../../../../../tests/test_muon_mixed_forward.py) compare each 512-channel slice with the corresponding full reference. They check dX, dW and RNG progression for fixed incoming gradients in eager and fullgraph execution. Each run checks the seed, initial state, ordered data, common initial readout, hardware, optimizer and final RNG. All-MX forward must also match the MXFP8 initial native readout. Late metrics average the last five evaluations. Common evaluation switches both projections and SiTU to BF16.

## Reproduction

Run from the repository root with the archived controls and both HOME devices. Existing runs are checked on read. For fresh training use a new root with copies of `controls`, `selective/endpoints.csv` and `vo` from the parent study. The profiler reads the archived training paths. The projection probe also needs the [verified local snapshots](../../updates/snapshots.csv) in `snapshots`.

```bash
for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m benchmarks.muon_mixed_forward --shard "$g" &
done
wait
python -m benchmarks.report_muon_mixed --quality-only
for g in 0 1; do
  (
    export CUDA_VISIBLE_DEVICES=$g CUBLAS_WORKSPACE_CONFIG=:4096:8
    python -m benchmarks.profile_muon_mixed --shard "$g" --snapshots "$snapshots"
    python -m benchmarks.profile_muon_mixed --shard "$g"
  ) &
done
wait
python -m benchmarks.report_muon_mixed
```

Use a separate `--out` directory to retain the original timing JSON. The final reporting command expects both sets of timing files in the study's `mixed` directory.
