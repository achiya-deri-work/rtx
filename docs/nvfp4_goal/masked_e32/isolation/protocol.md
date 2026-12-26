# E32 precision isolation

Start with the [per-sample Sinkhorn protocol](../per_sample/protocol.md). Keep head dimension 64, BF16 bidirectional attention, FP32 RoPE tables, prenorm and QK RMSNorm, no sink, per-sample Sinkhorn and pooled QB and repair. Both projections include QKV and O. Both SiTU branches include the shared and routed experts. Precision switches change forward and backward products together.

| Scope | QKV and O | Shared and routed SiTU | Source |
|---|---|---|---|
| Control | MXFP8 | MXFP8 | Repeated for each comparison |
| projections | NVFP4 | MXFP8 | New masked-byte run |
| ffn | MXFP8 | NVFP4 | New masked-byte run |
| all | NVFP4 | NVFP4 | [Original per-sample pairs](../per_sample/README.md) |

A pair keeps the same optimizer, device, initialization, byte windows, corruption and replay order. Training scores, accuracy and gradient norms of the full MXFP8 arm must reproduce its original 1,500-update record exactly. The report checks held-out controls after 12, 384, 756, 1,128 and 1,500 updates. Evaluation uses each arm's own precision and also copies trial weights to the MXFP8 arm, checks its predictions, restores its original weights and checks its original score.

The measured effect of enabling both groups can differ from the sum of enabling each alone. The interaction column subtracts both individual loss changes from the combined change within each seed. It includes the effects of changing model trajectories and any changes in stochastic rounding draws. These experiments do not separate QKV from O, shared from routed experts, or forward from backward precision. The control is genuine MXFP8 throughout those operations. No throughput claim compares two different sessions directly.

## Reproduction

Run each GPU separately from the repository root in the [same environment](../protocol.md) with an empty output directory. GPU 0 uses AdamW and GPU 1 uses Muon plus AdamW. All six pairs per card use the same schedule file.

```bash
set -e
base=docs/nvfp4_goal/masked_e32
export CUDA_VISIBLE_DEVICES="$gpu"
opt=adamw
screen="$base/maskstack0.json"
if (( gpu )); then
    opt=muon
    screen="$base/../quant_prep/e32_decoder/stack/stack1.json"
fi
for seed in 741 742 743; do
    order=()
    if (( (gpu + seed) % 2 )); then order=(--reverse); fi
    for scope in projections ffn; do
        python -P -m benchmarks.compare_situ_e32_decoder "$out/$scope$seed-gpu$gpu.json" \
            --opt "$opt" --registered --cached-router --masked-bytes --sinkhorn-scope sample \
            --seed "$seed" --repeats 93 --stack "$screen" --nv-scope "$scope" "${order[@]}"
    done
done
```

Use `python -m benchmarks.report_masked_isolation "$out" --corpus training_data/tinystories-train-00000.byte_tokens.npy` after both boards finish. Labels in the raw logs retain the trainer convention. The trial is called `publish` even when only the projections switch to NVFP4. Its `plans` record describes the routed expert schedule. The `stack` entry holds the projection and shared-expert candidates selected for each precision.
