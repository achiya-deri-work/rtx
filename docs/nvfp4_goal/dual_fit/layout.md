# H128 paired fit experiment

Each warp owns a logical 16×16 tile. Lane L loads eight BF16 values with coordinates (L % 16, 8 × floor(L / 16) + j). The baseline repeats both sets of range and reciprocal operations in every lane.

| Owner | Candidate | Inputs | Output |
|---|---|---|---|
| Even lane | /6 | Warp maximum and bank factor | E4M3 code, FP32 scale and reciprocal |
| Odd lane | /4 | Same | Alternative code, scale and reciprocal |
| Broadcast version | Both | Own eight weights and both broadcasts | Lower-error word and scale at original lane |
| Paired version | One per lane | Own eight weights and adjacent lane's eight | Compare two warp reductions, select original eight from winning lane |

The paired version adds adjacent losses before the distance 2, 4, 8, 16 XOR exchanges, matching the original reduction tree for each candidate. Ties choose /6.

| Buffer | Producer | Completion | Reader | Last use |
|---|---|---|---|---|
| Candidate scales and losses | Lane registers | Warp shuffles | Same warp | Code selection |
| Forward words | Each original lane | Existing CTA barrier | Coalesced forward store | Kernel exit |
| Transpose words | Three existing register exchanges | Same CTA barrier | Coalesced transpose store | Kernel exit |
| Scale bytes | Lane zero per warp | Same CTA barrier | Scale stores in first 64 threads | Kernel exit |

Use the ordinary published grid as control. Require byte equivalence across both orientations and validation on changed replay inputs, then screen complete E128 updates with registered Muon and inline stochastic rounding. Only spend paired trials on plausible improvements. A worthwhile change must improve forward and forward plus backward without losing a repeatable amount on the full update. Keep the separately measured 1.35× directional goals.

## Deferred transpose

The forward-only path in [situ_delay_bank](../../../benchmarks/situ_delay_bank.py) uses the same 512-thread CTA and the same 16×16 decision tree as the dual writer. For each deferred bank it skips writing the transpose, returns empty placeholders and saves views of the forward FP4 words and E4M3 codes. With E128 and D768, this defers 13.5 MiB of gate/up writes and 6.75 MiB of down writes. The original backward reads a complete transpose. The new backward has to read the forward bank and create that same transpose before consuming it.

Each transpose CTA covers 64 rows and 64 columns. Its 128 threads each read 16 consecutive bytes. Two consecutive lanes cover one row. At lane L, input row floor(L/2) owns the four eight-value chunks beginning at column (L mod 2) × 32. XOR lane distances 2, 4 and 8 exchange the three coordinate bits within an 8×8 nibble block. Each of the four resulting words belongs to output row (L mod 2) × 32 + 8j + (floor(L/2) mod 8), column group floor(L/16). The shared swizzle uses output-row bits 2 and 5 to select two bits of the column group. Threads read the same permutation after one CTA barrier. Consecutive lanes then store eight words per output row. Sixteen scale loads select one copy per square, and 64 threads each write four scales for the transposed row.

| Buffer | Write completion | Consumer | Lifetime |
|---|---|---|---|
| Packed rows and original scale codes | Forward grid exit | Forward GEMMs and delayed transpose | Saved across the forward/backward boundary |
| Transposed words in shared memory | One CTA barrier | Coalesced store | One CTA |
| Down transpose | Side stream joins caller in the split schedule | Hidden gradient projection | Until that projection completes |
| Gate/up transpose | Second join in the split schedule | Input gradient projection | Until dX completes |
| Down weight gradient | Independent product | Optimizer | Through clipping and update |

The [graph rewrite](../../../benchmarks/situ_overlap_bank.py) matches the specific full backward on Torch 2.15. It preserves the two original stochastic rounding sites and the producer inputs for both transposes. The gradient argument on the standalone transpose forces backward placement before rewriting. After rewriting, the merged operations depend on the real gradient operands. The GPU work stays inside the measured backward graph. Side-stream storage is recorded and rejoined using the existing paired launcher. A bounded stream pool can fall back to serial execution. No hardware overlap fraction is inferred from timings.
