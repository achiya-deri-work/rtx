# Which weight gradients affect Muon loss?

[All scores and seed differences](summary.csv) · [Gradient trace](../trace/README.md) · [Input versus weight gradients](../README.md)

**SiTU had the largest mean gain among the four isolated changes.** Keeping the NVFP4 forward and input gradients, each intervention takes the local MXFP8 weight gradient from just one projection family across the six blocks. The model, data, schedules and optimizer follow the [gradient split protocol](../protocol.md). Q and K share one intervention. V occupies the final third of the QKV weight rows. SiTU includes gate, up and down as a single local derivative. Other projections still return NVFP4 dW.

The table reports three-seed means in nats per masked byte. The additional validation window contains 157,696 targets at step 1,500. The last column averages changes at steps 1,221, 1,314, 1,407 and 1,500 on the original 19,712 targets. All evaluations below use the native NVFP4 forward. Negative changes favor the intervention.

| MXFP8 dW | Additional loss | Change | Seeds improved | Late change |
|---|---:|---:|---:|---:|
| None | 0.45065 | — | — | — |
| V | 0.44933 | −0.00132 | 2/3 | −0.00179 |
| O | 0.44889 | −0.00176 | 2/3 | −0.00270 |
| Q and K | 0.45143 | +0.00077 | 2/3 | −0.00498 |
| SiTU | 0.44638 | −0.00427 | 2/3 | −0.00790 |
| All | 0.44344 | −0.00722 | 3/3 | −0.01016 |

SiTU alone recovered 59% of the mean gain from switching all dW on the larger window, and 78% on the late average. It improved all three seeds on the late average and on the additional window with a common MXFP8 evaluator. The third seed regressed by 0.00076 on the additional window with native evaluation. Q/K changed rank across checkpoints. The gain from an isolated change cannot be added to other gains. The 12 interventions are exploratory and include duplicated work. They establish no speedup.

## Controls and reproduction

GPU 0 ran V and O. GPU 1 ran Q/K and SiTU. Each board reproduced the all-NVFP4 controls through 105 updates on all three seeds. Each also reproduced the full 1,500 updates of the all-MXFP8-dW intervention on seed 741, including both evaluation formats and final RNG state. The remaining control trajectories come from the previous study. Each new intervention trains 1,500 steps from initialization. The V and Q/K tests verify that the correct weight rows change while preserving the other rows, forward output, input gradient and random stream in eager and compiled execution.

Use the [trace environment](../trace/protocol.md) and a new directory `out`. Run from the repository root.

```bash
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.masked_gradient_roles 0 "$out" &
first=$!
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.masked_gradient_roles 1 "$out" &
second=$!
wait "$first"
wait "$second"
python -P -m benchmarks.report_masked_gradient_roles --root "$out"
CUDA_VISIBLE_DEVICES=0 python -P -m pytest -q tests/test_masked_gradient_trace.py
```

[Interventions](../../../../../../benchmarks/masked_gradient_roles.py) · [Report](../../../../../../benchmarks/report_masked_gradient_roles.py)
