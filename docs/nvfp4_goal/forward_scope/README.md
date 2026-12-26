# Which forward calculation changes learning?

[Per-seed results](endpoints.csv) · [Forward and derivative study](../gradient_split/README.md) · [Main matrix](../matrix/README.md)

**QKV is the first place to investigate.** Replacing just QKV forward
recovered 54% of the improvement from switching all three forwards when
evaluating the trained weights in BF16. The QKV and SiTU interventions
were almost tied at native precision. These percentages are relative to
the change in forward precision at fixed NVFP4 derivatives, not the entire
gap to training with MXFP8 derivatives too.

## Results at 600 steps

All rows use the NVFP4 local backward rule for QKV, O and SiTU. The label
indicates which forward computations use MXFP8 in every layer. Native
evaluation uses that same selection. Common evaluation uses BF16 throughout
these sublayers. Values are means of seeds 711, 712 and 713. Loss is in
nats per held-out byte. Lower is better.

| MXFP8 forward | Native loss | Accuracy % | Common loss | Common accuracy % | Native loss reduction | Common loss reduction |
|---|---:|---:|---:|---:|---:|---:|
| None | 0.93969 | 71.297 | 0.93515 | 71.486 | — | — |
| QKV | 0.93433 | 71.523 | 0.92959 | 71.641 | 0.00536 | 0.00555 |
| O | 0.93657 | 71.376 | 0.93337 | 71.474 | 0.00311 | 0.00177 |
| SiTU | 0.93446 | 71.476 | 0.93260 | 71.531 | 0.00522 | 0.00255 |
| All three | 0.92554 | 71.724 | 0.92494 | 71.731 | 0.01415 | 0.01020 |

On common BF16 evaluation, QKV lowered loss by 0.00777, 0.00744 and
0.00145. O lowered it by 0.00397, 0.00088 and 0.00047. SiTU lowered it
by 0.00485 and 0.00441 but raised it by 0.00161 on the last seed.
The three individual reductions sum to 0.00988 at common precision and
0.01370 at native precision. The combined effect exceeds those sums by
0.00033 and 0.00045 respectively. This design cannot identify individual
interactions, and the small differences between interventions warrant
caution with three seeds. Neither Q, K and V individually nor activation
and weight precision have been isolated here.

## Design and provenance

All 15 runs used HOME RTX 5090 GPU 1, PyTorch 2.15.0+cu132, the 32,067,840
parameter six-layer causal decoder, 16 × 512 targets per update and the
same held-out 131,072 targets. RMSNorm, QK norm, BF16 attention, no sink,
logical-matrix Muon with Nesterov and five iterations, AdamW elsewhere,
global norm clip 1 and learning rate 0.0003 were fixed. The audit checked
initial weights, training and validation digests, step-zero common metrics,
finite trajectories, optimizer recipe and source hashes. Each fresh
all-NVFP4 control also matched the corresponding archived control's
initialization, data and step-zero metrics. Their final native losses
differed by up to 0.00344. Use the fresh controls for these comparisons.

At a switched sublayer the [diagnostic](../../../benchmarks/eden_forward_scope.py)
calculates an MXFP8 value and a parallel NVFP4 calculation at the same
input. It propagates the incoming gradient through the NVFP4 branch,
including its own saved operands. The incoming gradients can change as
the model changes. Timing and memory include duplicate work and have no
role in performance qualification. In each JSON the `forward_override`
map specifies the actual forward and `derivatives` the local backward.
The file name, `projections` and `mlp` fields identify the underlying
training recipe before the override.

## Reproduction

To audit the archived runs, use the [pre-panel source copy](../qkv_source/README.md#reproduction) and pass this directory's absolute path to the report. The H256 panel changes alter the recipe fingerprint.

Run on one idle SM120 board from the repository root. Use a fresh
directory and the TinyStories byte cache.

```bash
out=$(mktemp -d)
for arm in none all qkv o situ; do
    python -m benchmarks.eden_forward_scope "$out" "$arm"
done
python -m benchmarks.eden_forward_scope "$out"
```
