# Scaling, projection pairs and expert errors

## Dense training

This extends the [original model and controls](../protocol.md). Every run keeps RMSNorm before attention and SiTU, Q/K RMSNorm before RoPE, and the final RMSNorm. All use standard depth-scaled initialization, inverse-CDF truncation at ±2σ, plain BF16 residual additions and the same Muon and AdamW partition. LayerScale and post-branch normalization are disabled.

- The default forward encoder evaluates both amax/4 and amax/6 per 16-element block, after applying the same tensor and row factors. It selects the lower reconstruction error after rounding the E4M3 scale and E2M1 values. In the control, every NVFP4 attention projection and SiTU forward operand uses amax/6. This includes the SiTU gate epilogue. The backward algorithm and random draws are fixed within each paired batch size. Backward still consumes the saved operands from the corresponding forward, so its inputs can change.
- The /6 probe overrides CuTe methods only inside dedicated workers. Independent Torch E2M1 rounding reproduced the decoded values of 8,126,464 elements across five operands per board. Scale agreement on the internal SiTU output was 97.70% against a recomputation from the saved BF16 gate and up values. That check includes the effect of the BF16 rounding boundary and cannot establish bitwise equality for the internal FP32 gate.
- An upgraded tail changes only the selected projections in the final four blocks. Q/K, gate/up and the backward algorithm stay NVFP4. Down changes how the forward activation is obtained as described in the original protocol. Pair tests compare against the same precision on the full trio. The interaction test uses MXFP8 as the high-precision option.
- For the short runs, use seeds 711 and 712. Reuse the verified earlier controls at batch 8. Rebatch the same 8,000 sequences with no token reordering, at length 512. There are 1,000 or 500 steps at batch 8 or 16, with the same LR endpoints and 10% warmup by consumed tokens. A batch-size change here also changes the number of updates. It is a fixed-data comparison without LR retuning. Validation always uses the same disjoint 65,536 targets. Report three-evaluation means ending at 2.048M and 4.096M targets. The later window covers 80%, 90% and 100% of the training data.
- At 16 blocks and batch 8 the [3,000-step schedule](../long/protocol.md) uses seeds 713 and 714 and 300 warmup steps. Measure the interaction over five-evaluation windows within those runs. The short and long screens have different seeds and warmups. Do not fit a scaling law or treat their evaluations as independent replications.
- The reporter checks initial state, data, schedule, model, hardware, source identity, RNG and common initial evaluation for each matched comparison. A common readout evaluates all trained models with BF16 hidden projections and SiTU. Native scores use each arm's own precision. The same validation examples are used repeatedly.

For loss L, define the tail effect at each scale policy by subtracting the unprotected loss from the protected loss. Subtract the /6 tail effect from the 4/6 tail effect. A negative result means the high-precision tail helps more with 4/6. It does not guarantee that the combined recipe beats both single changes. Report individual seeds alongside means.

## RoPE

The [decoder](../../../../rtx/models/decoder.py) constructs sine and cosine in FP32 directly on the target device. After per-head Q/K RMSNorm it widens BF16 Q/K, rotates in FP32, then casts the rotated Q/K to BF16. These runs never call a model-wide BF16 conversion. The [precision test](../../../../tests/test_nvfp4_tail.py) checks the actual tables and a complex multiplication reference. A separate CPU check on a fresh D64, length-512, theta-10000 table found a precision trap in the original general decoder. Before the RoPE fix, calling `.bfloat16()` on the module converted 16,343 of the 16,384 cosine entries to different values, then restored their dtype to FP32. The decoder now regenerates from the original geometry and theta in FP32 on the destination device. Its derived tables remain nonpersistent.

## Reproduction

Use the [original environment](../protocol.md) and retain the original screen and longer reference files. The study predates the decoder cast fix. For strict source-hash verification the commands below restore only the original decoder in a temporary source tree. They leave the working copy intact. The seed-to-device assignment is checked. Use distinct Python processes for each configuration of the packer. The routed probe requires the corresponding verified BF16 checkpoints from the [trained transfer study](../../trained_inference/transfer/README.md).

```bash
out=$(mktemp -d)
src=$(mktemp -d)
cp -R rtx "$src/"
mkdir "$src/benchmarks"
cp benchmarks/*.py "$src/benchmarks/"
git show a54288e28e7554acbe038e00e42fd48fb242a1dd:rtx/models/decoder.py > "$src/rtx/models/decoder.py"
export PYTHONPATH="$src"
for g in 0 1; do
  (
    set -e
    export CUDA_VISIBLE_DEVICES=$g CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4
    python -P -m benchmarks.tail_grid "$((711+g))" --root "$out"
    python -P -m benchmarks.tail_six "$((711+g))" --root "$out"
    python -P -m benchmarks.tail_bf_pairs "$((711+g))" --root "$out"
    python -P -m benchmarks.tail_long_six --seed "$((713+g))" --root "$out/long-six"
    python -P -m benchmarks.tail_expert_sum "$storage" --shard "$g" --out "$out/experts"
  ) &
done
wait
python -P -m benchmarks.report_tail_grid --root "$out"
python -P -m benchmarks.tail_long_six --root "$out/long-six"
python -m benchmarks.view_tail_grid --root "$out"
```
