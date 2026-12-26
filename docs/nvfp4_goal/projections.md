# Projection training schedules on SM120

Two HOME 5090s, Torch 2.15.0+cu132, CuTe DSL 4.9. Fixed-scale forward
4/6 NVFP4, saved packed operands, RHT16 and stochastic MS-EDEN in backward.
The attention core stays outside these measurements. Each candidate includes
both dynamic packs and the two gradients. The controls are MXFP8 in both
directions. Each arm screens four schedules twice in opposite orders, selects
one by joint time, then runs held-out compiled CUDA Graph pairs in four
order-balanced groups separated by four seconds. Each group has four samples
per arm of twelve replays. Search costs differ by candidate and are recorded.

## Earlier six shapes

Require 1.35× forward and 1.20× backward in all four groups from the same
schedule. Numbers are MXFP8 time divided by NVFP4 time. [Original
screen](projtuned.json) · [Smaller dW tiles](projcompact.json) ·
[Opposite board](projcompact_confirm.json) · [All groups and percentiles](scorecard.csv).

| Projection | Tokens | D | Earlier F / B | New F / B | Opposite board F / B |
|---|---:|---:|---:|---:|---:|
| O | 4,096 | 512 | 1.107 / 0.865 | 1.075 / 1.125 | 1.094 / 1.120¹ |
| O | 8,192 | 768 | 1.562 / 1.124 | 1.514 / 1.330 | 1.546 / 1.357 |
| O | 8,192 | 1,024 | 1.619 / 1.184 | 1.670 / 1.350 | 1.658 / 1.346 |
| QKV | 4,096 | 512 | 1.466 / 0.959 | 1.423 / 1.109 | 1.477 / 1.102¹ |
| QKV | 8,192 | 768 | 1.530 / 1.247 | — | — |
| QKV | 8,192 | 1,024 | 1.730 / 1.412 | — | — |

¹ The 4K repeats used the extended peak schedule set. The larger QKV
results were retained because both phases already passed.

## More shapes

[Additional trials](projexpanded.json) · [Wider K tiles](projwide.json) ·
[16K original choices](projlong.json). GQA here has four query heads per KV
head, so the combined projection outputs 1.5D. The GQA tests time that
single linear layer. They do not measure head rearrangement or attention.

| Projection | Tokens | D | F / B | Groups passing F / B | Wider K search F / B |
|---|---:|---:|---:|---:|---:|
| GQA QKV | 4,096 | 512 | 1.481 / 1.061 | 4 / 0 | — |
| GQA QKV | 8,192 | 768 | 1.516 / 1.261 | 4 / 4 | 1.588 / 1.284 |
| GQA QKV | 8,192 | 1,024 | 1.473 / 1.217 | 4 / 4 | 1.464 / 1.179 |
| QKV | 8,192 | 512 | 1.469 / 1.281 | 4 / 4 | — |
| O | 8,192 | 512 | 1.454 / 1.614 | 4 / 4 | — |
| O | 16,384 | 768 | 1.340 / 1.798 | 1 / 4 | 1.329 / 1.800 |

D1024 GQA passed with K128, but the joint-time selector chose K256 when
given that option and missed backward. That result is schedule-sensitive.
At 16K the original schedule set also missed forward at 1.344×. The 4K
failures remain open. None of these experiments authorizes changing the
training defaults.

## What changed

- The [16-replay backward traces](projtiles_nodes.json) show the D768
  square dW GEMM dropping from 26.00 to 15.65 µs on GPU 0 when the grid
  expands from 36 to 72 tiles with 64×128. D1024 on GPU 1 dropped from
  25.15 to 19.54 µs. At D512, 64×64 reduced it from 14.08 to 6.37 µs.
  The same 64×64 choice slowed D1024. All outputs were identical under
  matched draws.
- A single launch handles both backward partners, using disjoint signs,
  uniforms and scale buffers. The two rotations remain independent.
- Each CTA can retain the two maxima of the **rounded BF16 scales** it
  just produced. Warp leaders publish into separate eight-word arrays.
  After the CTA barrier, two warps emit one FP32 partial per orientation
  per CTA. The existing two-block reduction completes both maxima.
  [Traces](projpeaks_nodes.json) show a net saving of about 0.6 µs at
  D768 in the gradient pack and reduction. A prototype writing one
  partial per warp instead made the final reduction slower.
- The tuner compares these choices before capture and stores them per
  device, matrix shape and packing policy. [Four eight-trial searches](projtuner.json)
  checked exact output and both gradients at matched RNG state on GPU 0.
  Each hit the cache with zero additional trials on its second call.
  The tuner times an eager training graph. The speed comparisons above
  use independently screened compiled graphs.

```python
from dataclasses import asdict
from rtx.autotune.eden_projection import tune_eden_projection
from rtx.experimental_eden_projection import eden_projection

result = tune_eden_projection(x, weight, packing="fixed", max_trials=8)
y = eden_projection(x, weight, packing="fixed", **asdict(result.config))
```

## Reproduction

Use a fresh output directory. Run each comparison on an idle SM120 device.
The paired files include HOME GPU indices when merged from both boards.
The first two profile indices ran on GPU 0 and the other two on GPU 1.

```bash
python -m benchmarks.profile_eden_projection "$out/projtiles_nodes.json"
python -m benchmarks.profile_eden_projection "$out/projpeaks_nodes.json" --peaks
python -m benchmarks.tune_eden_projection "$out/projcompact.json" 1 3 5 2 --compact
python -m benchmarks.tune_eden_projection "$out/projcompact_confirm.json" 5 1 --compact
python -m benchmarks.tune_eden_projection "$out/projexpanded.json" 7 6 9 2 8 11 10 3 --peaks
python -m benchmarks.tune_eden_projection "$out/projwide.json" 11 7 8 --wide
python -m benchmarks.tune_eden_projection "$out/projlong.json" 11
python -m benchmarks.score_nvfp4_goal "$out"
```

## O schedule training replay

[Six matched pairs](projection_replay/matches.csv) on the [32M combined
model](stack/README.md), with RMSNorm, causal attention and both projections
and SiTU in NVFP4. Each run trained on 4,915,200 byte targets for 600 steps.
The only planned change within a pair was the O projection schedule. Both
arms use K128 and joint dY. The compact arm adds 64×128 dW, joint partner
packing and CTA maxima. QKV retains its previous schedule. All twelve
runs finished. Seeds 711–713 agree on initialization and data hashes, and
on both validation readouts before training.

| Optimizer | Control loss | Compact loss | Difference | Common BF16 loss difference | Accuracy difference | Control / compact tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| AdamW | 1.049476 | 1.049069 | −0.000407 | −0.000962 | +0.0013 pp | 850k / 842k |
| Muon + AdamW | 0.939556 | 0.939997 | +0.000442 | +0.000167 | −0.0481 pp | 578k / 581k |

The compact runs and control runs were sequential on GPU 0 for AdamW
and GPU 1 for Muon. The throughput entries average the three per-seed
medians after the first 100 steps. These timings do not demonstrate a
whole-model speedup. All loss differences are compact minus control.
The control itself varied relative to [previous runs](stack/README.md).
Average repeat differences were +0.00116 and +0.00066 respectively.
These are short schedule checks. The separate question of precision
parity with MXFP8 remains open.

```bash
for opt in "" "--muon"; do
    python -m benchmarks.train_eden_projection "$out" fixed --stack --compact-o $opt
    python -m benchmarks.train_eden_projection "$out" fixed --stack $opt
done
python -m benchmarks.report_eden_replay "$out"
```

The [deterministic check](projection_replay/deterministic) repeats seed 711
for 20 steps with each optimizer. Within each optimizer the recorded
training loss, gradient mean and maximum, clipped step count, validation
loss and accuracy in both readouts, and range probes match exactly. The
only differing field in the final records is peak allocation. This check
compares aggregate metrics and does not establish identity of every model
parameter. Reproduce on the same Torch stack with a fresh output path.

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 python - "$out/deterministic" <<'PY'
import sys
import torch
from benchmarks.train_eden_projection import main

torch.use_deterministic_algorithms(True)
args = sys.argv + ["fixed", "--stack", "--steps", "20", "--seeds", "711"]
for optimizer in ([], ["--muon"]):
    for flags in ([], ["--compact-o"]):
        sys.argv = args + flags + optimizer
        main()
PY
```
