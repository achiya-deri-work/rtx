# Refreshing MXFP8 expert weights once per validation

[Runner](../../../benchmarks/probe_situ_refresh.py) · [Timings and setup](refresh.csv)

The E128 validation pass uses one set of training weights across 16 consecutive batches. The candidate refreshes MXFP8 versions of the shared and routed expert weights once per pass, then replays a no-grad CUDA graph per batch. Both refresh and input copies are timed. Other weights remain live and shared, including QKV and O. The candidate preserves the original BF16 rounding at each residual addition with the [explicit rounding probe](../../../benchmarks/probe_situ_rounding.py). Ordinary no-grad compilation can otherwise change the scores.

| Optimizer | Training format | Original ms | Candidate ms | Median paired speedup | Extra resident allocation |
|---|---|---:|---:|---:|---:|
| AdamW | [MXFP8](fresh0.json) | 203.33 | 199.28 | 1.018× | 153.39 MiB |
| AdamW | [NVFP4](freshcross0.json) | 200.53 | 198.24 | 1.014× | 153.39 MiB |
| Muon | [MXFP8](freshcross1.json) | 198.36 | 196.79 | 1.010× | 153.39 MiB |
| Muon | [NVFP4](fresh1.json) | 200.88 | 198.73 | 1.012× | 153.39 MiB |

The ratio is the median of the 12 paired ratios. Times are individual medians. Resident allocation is the change in Torch allocated memory after warming the candidate with the training model already resident. It excludes reserved graph storage and is not a peak measurement.

The candidate matched loss and accuracy for 16 batches at each of steps 100, 200 and 300 on each of the four training trajectories. Each comparison ran four times, alternating execution order. All 300 training metric triplets agreed with their respective archived runs and the RNG state was unchanged. These are checks on scores, without a claim of bitwise logit equivalence.

The extra setup took 3.57–4.04 seconds per arm. At one validation pass per 100 steps the steady savings are small and a 3,000-step run cannot recoup this setup time. Keep the existing measured readout for the paired training study. The [routing experiment](README.md) uses the original readout throughout.
