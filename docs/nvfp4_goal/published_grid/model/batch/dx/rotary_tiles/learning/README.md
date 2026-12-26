# E128 router projection at 32K tokens

[Protocol](protocol.md) · [Seed pairs](paired.csv) · [Means](means.csv) · [Timing and memory](performance.csv) · [Speed comparison](../README.md)

**Keep BF16 projection optional.** The three Muon pairs favor the faster projection at equal GPU time. AdamW seed 712 loses at equal time and equal tokens. The comparison isolates router arithmetic within NVFP4 training. Both sides use NVFP4 forward and backward for the expert and attention projections. Neither side changes the precision of the attention core.

The candidate uses BF16 operands with FP32 output for the 768 to 64 router projection and BF16 projection gradients. Both arms retain the same subsequent routing operations. A second readout evaluates both states in BF16 with FP32 routing. Seeds 711–713 each use the same initial weights, ordered data and held-out windows within each pair. All 12 runs reached 3,000 updates (98,304,000 targets). The time comparison allows extra candidate updates.

## Held-out quality

Each seed contributes its mean over the five late evaluations at steps 2,600 through 3,000, or the corresponding measured time budgets. Changes are candidate minus FP32 control. Accuracy changes are percentage points. CSV accuracy values are fractions.

| Optimizer | Matched by | Native loss, FP32 → candidate | Δ accuracy | Common BF16 Δ loss | Common BF16 Δ accuracy |
|---|---|---:|---:|---:|---:|
| Muon | Tokens | 0.58542 → 0.58498 | +0.013 | −0.00053 | +0.023 |
| Muon | GPU time | 0.58542 → 0.58247 | +0.086 | −0.00301 | +0.106 |
| AdamW | Tokens | 0.62439 → 0.62557 | −0.056 | +0.00114 | −0.049 |
| AdamW | GPU time | 0.62439 → 0.62082 | +0.069 | −0.00360 | +0.075 |

| Optimizer | Seed | Equal tokens Δ loss | Δ accuracy | Equal time Δ loss | Δ accuracy | Updates at final time budget |
|---|---:|---:|---:|---:|---:|---:|
| Muon | 711 | −0.00055 | −0.014 | −0.00365 | +0.061 | 3,085 |
| Muon | 712 | +0.00070 | −0.007 | −0.00143 | +0.064 | 3,084 |
| Muon | 713 | −0.00149 | +0.058 | −0.00379 | +0.134 | 3,088 |
| AdamW | 711 | −0.00045 | −0.013 | −0.00972 | +0.239 | 3,097 |
| AdamW | 712 | +0.00366 | −0.143 | +0.00100 | −0.076 | 3,101 |
| AdamW | 713 | +0.00032 | −0.013 | −0.00200 | +0.043 | 3,097 |

Native and common readouts agree on the direction of all four mean loss changes. The AdamW time advantage depends heavily on seed 711. Three seeds do not establish equivalence.

## Training cost

Mean steady targets per second over updates 101–3,000 rose from 1.022M to 1.052M with Muon and 1.136M to 1.174M with AdamW. Maximum reported peak allocation was 3,623.1 / 3,623.5 MiB with Muon and 4,313.4 / 4,318.1 MiB with AdamW, control first. The training timer includes clipping and optimizer work. Each optimizer ran on a different board and the control ran first within each seed. Use the interleaved measurements linked above for speed decisions.

From the repository root, run `python -m benchmarks.report_situ_router_projection` to check the source records, stream hashes, training histories, initialization, evaluation steps and ±0.2% time matches and regenerate the CSVs.
