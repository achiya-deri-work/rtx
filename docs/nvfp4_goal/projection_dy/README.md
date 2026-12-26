# Does changing the incoming projection gradient improve learning?

[Interactive comparison](index.html) · [Methods](protocol.md) · [Summaries](summary.csv) · [Per-seed results](seeds.csv) · [Checkpoint scores](checks.csv) · [Timing groups](groups.csv) · [E128 training clock](clock_e128.csv)

**Keep the current defaults.** Choosing between two NVFP4 representations of the gradient entering QKV and O lowered validation loss in 10 of 12 Muon pairs. Mean loss still exceeded MXFP8 on every model. With AdamW the same change helped E32 and hurt E128 on all three seeds. Full-update speed stayed within 0.33% of standard NVFP4 in all eight comparisons.

The [selective follow-up](../selective_dx/README.md) compares this broad change with QK and O dX alone on both dense encoders and three additional seeds.

## What changed

The [E32 gradient probes](../masked_e32/projections/README.md) traced early V gradient spikes to the input derivative of O. The [D512 operand tests](../masked_dense/directions/gradients/output/README.md) isolated the gradient arriving at O. Later in training, Muon amplified small changes in the direction of the weight gradients. Both input and weight derivatives use the incoming gradient dY.

For each group of 16 values in each packing orientation, we tried mapping the largest absolute value to 6 and to 4. We chose the FP4 vector closest in direction and kept the existing MS-EDEN correction and stochastic scale rounding. Only QKV and O dY changed. The forward path, BF16 attention, QK RMSNorm, prenorm, SiTU and optimizers stayed fixed. This tests the combined change. It cannot isolate how much of the benefit came from O versus QKV, or from dX versus dW.

## Equal tokens

Each cell averages seeds 741–743 after 1,500 updates. Loss is in nats per masked byte on 128 additional held-out batches. MX and NV are the unmodified MXFP8 and NVFP4 controls. Δ is the two-choice result minus NV. A win means lower loss. The common Δ evaluates both learned weight sets through the same MXFP8 model.

| Model | Optimizer | MX loss | NV loss | Two-choice loss | Δ | Wins | Common Δ |
|---|---|---:|---:|---:|---:|---:|---:|
| E32 | AdamW | 0.46687 | 0.47795 | 0.47238 | −0.00557 | 3/3 | −0.00610 |
| E32 | Muon | 0.43158 | 0.44403 | 0.44249 | −0.00153 | 3/3 | −0.00139 |
| E128 | AdamW | 0.29431 | 0.29597 | 0.29791 | +0.00194 | 0/3 | +0.00189 |
| E128 | Muon | 0.27222 | 0.28057 | 0.27939 | −0.00118 | 3/3 | −0.00083 |
| D512 | AdamW | 0.48164 | 0.48820 | 0.48271 | −0.00549 | 2/3 | −0.00490 |
| D512 | Muon | 0.43686 | 0.45065 | 0.44911 | −0.00155 | 2/3 | −0.00140 |
| D1024 | AdamW | 0.44097 | 0.44810 | 0.44093 | −0.00717 | 3/3 | −0.00733 |
| D1024 | Muon | 0.38014 | 0.38937 | 0.38754 | −0.00183 | 2/3 | −0.00190 |

The Muon improvement recovered 12%, 14%, 11% and 20% of the original mean gap on E32, E128, D512 and D1024 respectively. MXFP8 still won all 12 individual Muon comparisons against the new packer at equal tokens. The common evaluator preserved the direction of every mean change against NV. On E128 Muon, one seed regressed by 0.000065 under the common evaluator. On the smaller validation window, the mean of the last two E32 Muon checks rose by 0.00065.

The apparent D1024 AdamW tie with MXFP8 is fragile. Seed 743 contributed 94% of the total gain over NV. MXFP8 still won on seeds 741 and 742. On D512, omitting seed 741 reversed the mean improvement for both optimizers. These are exploratory comparisons with three shared seeds on one corpus.

## Whole training updates on RTX 5090

Throughput includes the optimizer. The last column counts paired timing groups reaching 1.30× MXFP8 for the full model. Each ratio uses its own paired measurements.

| Model | Optimizer | Two-choice / MX | Two-choice / NV | Groups ≥1.30× |
|---|---|---:|---:|---:|
| E32 | AdamW | 1.155× | 1.0008× | 0/12 |
| E32 | Muon | 1.126× | 1.0002× | 0/12 |
| E128 | AdamW | 1.352× | 1.0012× | 12/12 |
| E128 | Muon | 1.324× | 0.9968× | 12/12 |
| D512 | AdamW | 1.296× | 0.9984× | 0/12 |
| D512 | Muon | 1.215× | 0.9991× | 0/12 |
| D1024 | AdamW | 1.433× | 0.9994× | 12/12 |
| D1024 | Muon | 1.256× | 0.9993× | 0/12 |

For E128 we also compared the candidate at 1,500 updates with the first MXFP8 timing boundary at or beyond the same training time. On the smaller original validation window the candidate beat MXFP8 on all six pairs. AdamW improved loss by 0.03538 and accuracy by 1.086 percentage points against 1,128 MXFP8 updates with 0.42–0.70 extra seconds. Muon improved loss by 0.01539 and accuracy by 0.534 points against 1,221 MXFP8 updates with 3.06–3.52 extra seconds. The faster model saw more data. The standard NVFP4 control already had a similar speed advantage.

## Coverage

The comparison uses 18 existing E32 trajectories and 54 new trajectories across E128, D512 and D1024. All 36 repeated controls reproduced their original training loss, accuracy and pre-clip norm at every update and all five original validation checks. The new runs used 8,192 tokens per update for dense models and 32,768 for E128. E32 used 8,192. The architectures differ in batch size, depth or width, so these results do not measure the effect of sparsity alone.
