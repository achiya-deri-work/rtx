# Precision attribution at 3,000 updates

Extend the [duration study](../duration/protocol.md) as a matched two-by-two comparison. Use its original MXFP8 and NVFP4 runs and control-derived margins. The endpoint gaps for the two pure recipes are already known. This is a follow-up diagnostic.

| Cell | QKV and O | SiTU |
|---|---|---|
| mx | MXFP8 | MXFP8 |
| projection | NVFP4 | MXFP8 |
| situ | MXFP8 | NVFP4 |
| fixed | NVFP4 | NVFP4 |

Run both missing cells from scratch on the same HOME card as each corresponding control pair. GPU 0 runs dense32 Muon and moe82 AdamW. GPU 1 runs dense32 AdamW and moe82 Muon. Alternate the order of the two new cells by seed. Reuse the pre-store training code. Verify archived control identity, starting parameters, ordered train and held-out hashes, common BF16 step-zero metrics, model settings, optimizer ownership, training duration, finite metrics and measurement cadence. Keep the router, attention core, residuals, clip threshold and optimizer fixed. Sparse SiTU changes both routed and shared feed-forward paths. The router can couple positions within a training pool.

At each update and within each paired seed, report the change in validation loss and accuracy from switching each factor alone. The interaction equals fixed − projection − situ + mx. To show dependence on the other layer's precision, include the change from situ to fixed and from projection to fixed too. Average the two conditional effects of each factor for a symmetric allocation of the full gap. Negative interactions or sign reversals can make percentages misleading. Keep signed differences. Use native and common BF16 readouts, the final checkpoint, and an average of the final five checkpoints per seed. The common readout recomputes routes. Precision also changes stochastic draws during optimization.

For each cell versus mx apply the same paired one-sided limits and frozen margins as the duration study. These three-seed tests are descriptive and unadjusted for multiplicity. Report differences in loss and in accuracy percentage points. Treat the seed as the unit of replication throughout. No per-checkpoint significance tests.

Use the original throughput and peak-allocation intervals. Also compare all four cells at a shared measured training duration within seed. Interpolate native quality at the shortest of the four durations after step 100. Repeat for the five late checkpoints and average within each seed. The arms can see different numbers of samples at equal time. The sequential controls and crossed arms are unsuitable for certifying kernel speed targets.
