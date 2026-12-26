# E32 SiTU derivative at 8,192 tokens

[Complete updates](updates.csv) · [Kernel timings](screen.csv) · [Rotary control](../axes/README.md) · [Routing validation at 3,000 steps](../../../bidi_phases/pools/README.md)

Use the existing schedule by default. The two-term reciprocal was a small positive candidate in 7 of 8 timing groups. It does not close the E32 gap to 1.25×. These runs kept global balancing with per-sample Sinkhorn. They are separate from the 3,000-step routing comparison.

| Optimizer | Arithmetic and cache policy | Median backward ms | Median update ms | vs MXFP8 | vs rotary NVFP4 |
|---|---|---:|---:|---:|---:|
| [AdamW](etbl0.json) | MXFP8 v4 | 5.130 | 9.645 | 1.0000× | |
| | NVFP4 rotary | 3.906 | 8.033 | 1.2013× | |
| | Two-term reciprocal | 3.904 | 8.024 | 1.2020× | +0.06% |
| | Two-term with ordinary cache priority | 3.913 | 8.033 | 1.2006× | −0.06% |
| [Muon plus AdamW](etbl1.json) | MXFP8 v4 | 5.013 | 11.278 | 1.0000× | |
| | NVFP4 rotary | 3.783 | 9.726 | 1.1580× | |
| | Two-term reciprocal | 3.779 | 9.705 | 1.1601× | +0.21% |
| | Two-term with ordinary cache priority | 3.787 | 9.719 | 1.1587× | +0.07% |

Each arm ran 524 steps from the same initial weights and data, seed 741. Every training history and all five validation checks matched the archived control of the same format exactly. The [interleaving protocol](../concurrent/protocol.md) uses 16 windows per arm with four seconds between groups. Ratios use paired group timings. Differences this small need independent repeats before promotion.

## What the isolated runs measured

The [first](mlut0.json) and [second](mlut1.json) HOME 5090 matched runs use corrected SiTU arithmetic on both the 8,192 × 512 shared path and the 32,768 × 128 routed path. The latter reuses gate codes and emits the route gradient. The earlier lut and vlut screens used older arithmetic for the shared path and are retained separately.

- Two-term division ran 1.027–1.029× on shared and 1.012× on routed. The combined packed FP32 arithmetic and paired Hadamard variant had lower median time but was only tested in isolation.
- A gate lookup alone ran at 0.66–0.72×, and both lookups at 0.30–0.33×. All candidates matched the packed dX and dW operands, both scale buffers and, where present, route gradients byte for byte on six input draws including signed zeros and extreme magnitudes.
- Removing the evict-first hint with two-term division reached 1.58–1.70× on repeated buffers. Each timed window replays six calls on the same addresses 16 times. Real layers use different buffers. The full update showed no advantage over two-term division alone.

## Reproduction

Use the [same environment and data](../concurrent/protocol.md) with one process per card. Set i to the physical device index with CUDA_VISIBLE_DEVICES set to that index. Use a fresh output folder b beside the products directory so the verifier can read the archived references.

```bash
rev=()
if [ "$i" = 1 ]; then rev=(--reverse); fi
python -P -m benchmarks.probe_e32_situ_table "$b/lut$i.json" gate table split gate+split table+split math+safe safe+split "${rev[@]}"
python -P -m benchmarks.probe_e32_situ_table "$b/vlut$i.json" split vec sums split+sums vec+sums vec+rht vec+rht+sums split+rht "${rev[@]}"
python -P -m benchmarks.train_e32_situ_table "$i" "$b/etbl$i.json"
python -P -m benchmarks.probe_e32_situ_table "$b/mlut$i.json" gate table split gate+split table+split vec sums vec+sums vec+rht+sums keep split+keep --matched "${rev[@]}"
# Once both cards have finished
python -P -m benchmarks.report_e32_situ_table "$b"
```
