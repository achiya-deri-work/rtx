# Separating attention derivatives on E32

The [common-state study](../gradients/protocol.md) supplies 150 saved comparisons and the original controls. The [timing study](../periods/protocol.md) supplies the joint QKV and O backward intervention. All new runs keep the same bidirectional D512 model with six blocks, pre-RMSNorm, QK RMSNorm, FP32 rotary tables, BF16 attention, no sink, one shared H512 SiTU and 32 H128 SiTU experts with four active per position. Sinkhorn runs per sequence. QB and repair pool 16 sequences of length 512. These results cover this encoder only.

## What each comparison identifies

For a projection Y = X Wᵀ with arriving derivative G, dX = G W and dW = Gᵀ X. In the output projection X is the attention result. Its derivative enters the attention core, including the V path. O dW updates only that projection before global clipping and the optimizer. Fused QKV dW changes all three gradient slices. These trials cannot assign the effect of QKV dW on learning specifically to V.

[Local results](local.csv) use the same pre-update state for each switch. The reference is MXFP8 backward on the NVFP4 forward. Pool squared components over V heads or O matrices and all six blocks, then compute relative L2 discrepancy, norm ratio and cosine. Report medians over 30 early or 33 late observations from three seeds. These observations are correlated. The FP32 master update includes decay. This answers what changes at a given state.

[Training trials](seeds.csv) let every policy learn independently from initialization. The primary metric is loss in nats per masked byte over 157,696 held-out targets after 1,500 updates. Each run uses 12,288,000 positions and 1,848,000 predictions. Report the difference from NVFP4 for each seed and its arithmetic mean. Negative favors the change. The common evaluator rereads every learned weight set through the MXFP8 graph on the same targets. This can change routing as well as rounding. A separate check averages the native losses at updates 1,128 and 1,500 on the original 19,712-target window. All three readings share the training histories. The [interaction](interactions.csv) is the joint change minus the sum of the two individual changes on each seed. It measures nonadditivity in these runs.

[Derivative selection](../../../../benchmarks/masked_e32_gradients.py) computes both paths, retains the NVFP4 forward and substitutes individual derivatives on device. We ran O dW, QKV dX and QKV dW with the [existing trainer](../../../../benchmarks/learn_masked_e32_gradients.py). Each reproduces the original first-step probe including gradient norm. O dX comes from the earlier experiment. The [projection comparison](../../../../benchmarks/masked_e32_projections.py) switches both dX and dW for one projection at a time. Both-path runs provide learning evidence only.

[Whole-model norms](norms.csv) use each run’s pre-clip gradient norm for all trainable parameters. The first three intervals partition training. The last 250 steps overlap the third interval. Summarize the per-seed median by its median across seeds. Clip rates here count norms above 1.

The [dY replay](../../../../benchmarks/trace_e32_projection_fit.py) captures a second diagnostic graph and verifies the first 12 warmup steps against the independent dY training run. At each sampled update it restores the native NVFP4 trajectory into both graphs. Compare full MXFP8 backward, two-choice dY and native NVFP4 in that order. Check the input batch score, exact routed indices and scores, post-step RNG, reference norms, complete original discrepancy tensors and all 1,500 native records. Keep only the native update. The resulting comparisons isolate a single change at each fixed state. The independent dY training run can visit other states. The spike count uses each head's raw V weight-gradient norm divided by the norm under full MXFP8 backward, with a strict threshold of 1.10.

## Single-pass kernels

[CuTe and Inductor experiments](../../../../benchmarks/e32_projection_fit.py) · [Training harness](../../../../benchmarks/train_e32_projection_fit.py)

- **mx, nv** use MXFP8 or NVFP4 respectively for QKV, O, routed SiTU and shared SiTU. The same optimized stack includes ordered embedding gradients, grouped Muon where applicable, narrow quota repair and inline gradient scale rounding.
- **out, qkv, attention** keep NVFP4 forward and replace the named projections' whole backward with the actual MXFP8 packers and products. The Inductor pass reserves the corresponding entries in the 24-seed batch and removes the placeholder random draw before code generation. This preserves the stream for all remaining NVFP4 sites. Verify all 1,500 records, five native checkpoints, both final scores and final RNG against independent runs for these three arms and both controls.
- **columns** changes the X and W column packs used by dW and dX respectively. For each 16-value block x, generate the two original E2M1 payload candidates q from divisors 6 and 4. For each fixed q, compute the least-squares factor (x·q) / max(q·q, 0.25). Divide by the outer scale, clamp to [1/64, 448], round to E4M3 and restore the outer scale to obtain s. Select the larger s(2x·q − s q·q), which minimizes squared error among the two refitted candidates. Both stay in registers until selection. This optimizes reconstruction of one block. No guarantee extends to the product or the update.
- **dy** compares the two payload directions for the arriving gradient in both layouts by squared cosine. It retains MS-EDEN correction and stochastic scale rounding. This experiment affects the direct projection packer only.
- **fit** combines columns and dy. All three packing experiments keep NVFP4 products and the original expert derivatives.

The [tests](../../../../tests/test_e32_projection_fit.py) independently decode both 512 and 1,536 output widths, verify per-block reconstruction against the reference including small, zero and large values, check unchanged dY bytes for columns and reject damaged records or timing order.

## Measurements

Each seed and optimizer runs eight captured graphs with 12 startup updates, followed by 16 samples of 93 consecutive updates per graph. Each pair follows ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with a four-second pause between groups. Reverse the labels by seed and board. Wall time includes optimizer and metric readback. CUDA phase events measure the final step of each interval. Exclude compilation, the deliberate pauses and evaluation. Pair the control and trial medians within each group. Summarize speed as the reciprocal of the median inverse ratio over 12 groups. Setup memory reports incremental allocator peaks on the first seed while other graphs can be resident. Later seeds reset the weights, moments, counters, maxima, data and random streams within the same captured storage.

## Reproduce

Use the [HOME environment and original data](../gradients/protocol.md#reproduce) from the repository root. Use a fresh directory shared by both workers. Run the following with board 0 for AdamW and 1 for Muon plus AdamW. Run one worker per board.

```bash
export CUDA_VISIBLE_DEVICES="$board" PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3 MAX_JOBS=2
python -P -m benchmarks.masked_e32_projections "$board" "$out"
python -P -m benchmarks.train_e32_projection_fit "$board" "$out"
python -P - "$out" "$board" <<'PY'
import sys
from pathlib import Path
import torch
from benchmarks import learn_masked_e32_gradients as prior
from benchmarks import report_masked_e32_gradients as trace

out, board = Path(sys.argv[1]), int(sys.argv[2])
for seed in trace.SEEDS:
    src = trace.ROOT / f"{trace.OPTS[board]}{seed}.npz"
    (out / src.name).symlink_to(src.resolve())
prior.study.setup()
with torch.cuda.stream(torch.cuda.Stream()):
    prior.run(board, out, trace.SEEDS, ("out_dw", "qkv_dw", "qkv_dx"))
PY
python -P -m benchmarks.trace_e32_projection_fit "$board" "$out"
```

After both workers finish, run `python -P -m benchmarks.report_e32_projection_fit --root "$out"`. The archive uses the original replay files in place. Run `python -P -m pytest -q tests/test_e32_projection_fit.py tests/test_situ_angle.py` to check the archived results and SM120 packers.
