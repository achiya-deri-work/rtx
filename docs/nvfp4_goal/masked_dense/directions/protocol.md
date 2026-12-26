# Forward values and local gradients in the D512 masked encoder

Use the [18.2M dense protocol](../protocol.md) with its original [D512 schedules](../d512/plans.json), three seeds, two optimizer recipes and 1,500 updates. Each trajectory sees the same 12,288,000 ordered bytes, with 1,848,000 hidden targets. Training masks vary with the seed. The attention core stays bidirectional BF16 with QK RMSNorm and FP32 RoPE, and every residual branch keeps RMS prenorm. All arms use the original FP32 masters, logical Muon splits, optimizer hyperparameters and global gradient clip. The Muon runs batch the updates of compatible logical matrices. They must reproduce the original native histories.

## Intervention

Each of QKV, O and SiTU receives the same local BF16 inputs and weights on both paths. The first letter in the results selects the forward value passed to the next operation. The second selects which path receives the incoming gradient and computes input and weight gradients. Here `m` means MXFP8 and `n` means NVFP4.

| Cell | Forward | Local backward |
|---|---|---|
| mm | MXFP8 | MXFP8 |
| nm | NVFP4 | MXFP8 |
| mn | MXFP8 | NVFP4 |
| nn | NVFP4 | NVFP4 |

For each switched layer, the benchmark returns a view of the selected forward value. A custom autograd function sends the incoming gradient unmodified to the other implementation. Both paths see the actual input delivered by the preceding layers. A control uses the same bridge with both roles assigned to one computation. The bridge does no floating-point addition or subtraction. Validation keeps the selected output.

SiTU is one sublayer, including gate/up, SiTU activation and down. The backward implementation uses its own gate and up preactivations and its own hidden representation, computed locally from the same SiTU input and weights. This comparison includes their effect on the derivative. It cannot attribute the measured difference exclusively to the precision of gradient GEMMs. In particular, a model with NVFP4 outputs and MXFP8 local gradients does extra work to compute that saved state. No hybrid speedup follows from this study.

## Validation and scoring

Each optimizer uses the same physical board as the original training experiment. Controls must reproduce all archived training losses, accuracies and gradient norms, every native checkpoint and both final evaluation formats on both [validation windows](../precision_tail/protocol.md). All runs check the input stream, validation and initial weight hashes, first-step loss and accuracy, final RNG state for the chosen backward path, finite optimizer state, and preservation of each model after exchanging weights for evaluation. The initial validation checkpoint follows 12 actual training updates.

The original 19,712-target window is scored after 12 updates and every 93 updates thereafter. The additional 157,696-target window uses a disjoint part of the same shard and is scored at step 1,500. Both validation windows reuse the learned weights. For the original window `mx` evaluates every model with MXFP8 throughout, while `native` uses each arm's forward precision. At the final step the `nv` evaluation uses NVFP4 throughout for the affected linears. Loss is in nats per hidden byte. Accuracy columns in the CSVs use percent, so their differences use percentage points.

For a fixed evaluator, the loss contribution assigned to forward is the mean of nm − mm and nn − mn. The contribution assigned to backward is the mean of mn − mm and nn − nm. These sum to nn − mm. The interaction is nn − nm − mn + mm. A large interaction makes the result depend on which other path is present. Report the conditional changes alongside the averages. A negative loss change favors the NVFP4 choice. Each mean uses three paired seeds and `_sd` gives the sample standard deviation across seeds. Repeated evaluations and checkpoints do not add independent seeds.

## Reproduction

Use the [HOME environment](../../masked_e128/protocol.md). Set `out` to a fresh directory shared between both processes. Run from the repository root. The study checks the archived source data and control records, including the earlier precision-switch results.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH="$PWD" CUDA_HOME=/usr/local/cuda-13.2
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.masked_precision_directions adamw "$out" &
adam=$!
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.masked_precision_directions muon "$out" &
muon=$!
wait "$adam"
wait "$muon"
python -P -m benchmarks.report_masked_precision_directions --root "$out" --corpus training_data/tinystories-train-00000.byte_tokens.npy
CUDA_VISIBLE_DEVICES=0 python -P -m pytest -q tests/test_masked_precision_directions.py
```

Omit `--root` to regenerate the archived results. The optional `--corpus` verifies the additional validation inputs directly against the shard. The GPU tests hold the input, parameters, incoming gradient and RNG state fixed for each of QKV, O and SiTU in both directions.

[Training](../../../../benchmarks/masked_precision_directions.py) · [Analysis](../../../../benchmarks/report_masked_precision_directions.py) · [Tests](../../../../tests/test_masked_precision_directions.py)
