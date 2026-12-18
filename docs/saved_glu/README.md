# Saved GLU activations and MXFP8 Q/K training

Saving the gated product in MXFP8 is a reasonable option when the model
already keeps a BF16 product. An aligned product takes **48.4% fewer bytes**.
Recomputation still has the smallest retained product footprint. On the
native MXFP8 MLP, saving the packed product preserved every logged training
loss and gradient norm in one 2,048-step comparison.

## Which activation to save

```python
import rtx

# Native MLP. Reuse the MXFP8 product already produced in forward.
mlp = rtx.MXFP8MLP(512, 768, device="cuda", backward_state="mxfp8")

# Existing BF16 gate/up and down projections. Keep forward in BF16.
y = rtx.glu_down(gate_up, down_weight, activation="silu", backward_state="mxfp8")

# Standalone gate/up projection. Retain both preactivations.
glu = rtx.MXFP8GLU(512, 768, device="cuda", backward_state="mxfp8")
```

| Interface | Default | What `backward_state="bf16"` or `"mxfp8"` retains |
|---|---|---|
| `MXFP8MLP`, `NVFP4MLP` and functional equivalents | `"recompute"` | The gated product used for down dW. Native projections still recompute gate and up for their derivatives. |
| `glu_down(gate_up, down_weight)` | Matches `hidden_dtype`, normally BF16 | The product for down dW. The original BF16 gate/up values supply the activation derivatives. |
| `MXFP8GLU`, `mxfp8_glu` | `None`, forward only | Gate and up separately. Their product alone cannot recover both derivatives. |

`glu_down` expects CUDA BF16 tensors `[..., 2H]` and `[O, H]` with gate first.
It computes SiLU, GELU, ReLU or SiTU (caps 4 and 25) and multiplication in
FP32. Choose `hidden_dtype="mxfp8"` to round the product before **both**
forward and backward. This path decodes to BF16 for the ordinary down GEMM.
With only `backward_state="mxfp8"`, forward still consumes the BF16 product.
The MXFP8 product is rounded directly from FP32. The packing axis is H,
with an E8M0 scale for every 32 E4M3FN values and padding on the last block.

An aligned [4096, 768] product costs 6 MiB in BF16 or 3.09375 MiB in MXFP8.
Across 18 layers that is 108 MiB or 55.6875 MiB. These counts exclude other
saved tensors, allocator pools and temporary buffers. For standalone GLU,
double the product figures for two preactivation planes. For eligible on-chip and prequantized configurations, the epilogue
rounds the gate and up accumulators to BF16 in shared memory and writes the
two MXFP8 planes directly. Each plane has independent padding and scales.
RTX checks the selected schedule after any first-hit search. Schedules
without the required exchange space or alignment, fragment quantization
and TMA output stores keep the two-pass pack.
Backward decodes the saved planes inside the activation derivative kernel. Native MLPs with packed forward directly retain payload and scale
bytes. Saving BF16 in that case stores the decoded product. The down weight
gradient still needs quantization along its own reduction axis.

All training paths use first-order straight-through gradients. Standalone
GLU supports SiLU, GELU and ReLU. Use `output_format="mxfp8"` for a
differentiable packed result when H is divisible by 32. Compile the producer
and its `.dequantize()` consumer together. The raw pair from
`mxfp8_glu_packed` remains inference-only.

These policies are experimental and leave parameter names and checkpoints
unchanged. Pass storage choices again when reconstructing a layer.
MXFP8 MLP tuning measures the requested storage mode and caches its winner
separately. It can fuse product decoding into down dW preparation.
See the [follow-up study](../transformer_stack/saved_mlp.md).
With all three gradients requested, `MXFP8MLPConfig(backward_overlap=True)`
can overlap down dW with gate/up backward after the derivative launch. Bound deployment plans require
recomputation. In the selective BF16 and BF16-gate MLP paths saving also
retains gate/up values when needed for their derivatives. If only the down
weight trains, the saved path can release the input and gate/up projection.
This does not release a model parameter still owned by its module.

For static schedules, Inductor can capture the saved forward and backward.
A runtime-selected schedule carries a CPU plan token from each forward to
its backward. These two dispatch boundaries stay outside automatic CUDA
graph capture. The surrounding GPU work can still be captured. See the
[compiled transformer profile](../transformer_stack/README.md) for the effect
of prequantization, graph replay and saving versus recomputing at 16K tokens.

## Activation memory and step time

Torch 2.15.0+cu132, 8,192 tokens and BF16 model tensors on two RTX 5090s.
Both arms of each comparison used the same device.
Each row compares warmed forward and backward graph replays with the same
inputs, parameters and upstream gradient. Live and peak are separate eager
allocator measurements above the warmed starting allocation. Live includes
the returned output after forward. Peak includes gradients. Timings exclude
optimizer work, compilation, capture and host dispatch.

| Change | Median µs A → B | Speedup | Live MiB A → B | Peak MiB A → B |
|---|---:|---:|---:|---:|
| Standalone GLU, two-pass → fused MXFP8 save and decode | 206.05 → 178.15 | 1.156× | 24.38 → 24.38 | 81.88 → 57.88 |
| Native MLP, recompute → save MXFP8 product | 1235.40 → 1135.33 | 1.088× | 8.00 → 14.19 | 68.00 → 62.94 |
| Native MLP with saved MXFP8, serial → overlapping backward | 1095.30 → 1061.84 | 1.031× | 14.19 → 14.19 | 62.94 → 62.19 |
| Projected bidirectional MHA64, previous → current | 492.75 → 485.43 | 1.015× | 37.38 → 29.38 | 85.38 → 85.38 |
| Projected causal GQA64, previous → current | 360.42 → 357.62 | 1.011× | 25.00 → 23.00 | 67.00 → 67.00 |
| Four layers, previous recompute → current saved and overlapped | 7539.41 → 6945.75 | 1.085× | 247.00 → 239.75 | 338.32 → 287.75 |
| Four layers, current recompute → current saved and overlapped | 7521.44 → 6945.11 | 1.083× | 215.00 → 239.75 | 336.57 → 287.75 |

The GLU and MLP use input width 512 and hidden width 768. Their standalone
outputs and all gradients matched exactly. The two attention cases include
separate input projections, eight query heads, eight or two KV heads, and
lengths [256, 512, 768, 512] repeated four times. The new path releases
BF16 V and checks invertibility inside the paired backward kernel. Output
matched exactly and the largest gradient relative L2 difference in the two
attention cases was 0.000089. Savings require that no other owner retain V.

The four-layer benchmark stacks that packed bidirectional encoder with
pre-layer normalization, residual connections and native SiLU MLPs.
Saving the product costs 6.1875 MiB per layer over recomputation. Releasing
BF16 V saves 8 MiB per layer relative to the previous attention path.
The observed peak includes temporary gradients and can change with depth.

[Repeated gradients](stack_gradients.json) use the same weights, inputs and
upstream gradient for 12 replay pairs on the current code. Forward outputs
matched exactly. For each pair we took the largest relative L2 difference
across gradient tensors. The median was 1.354% between successive recompute
replays, 1.192% between successive saved replays and 1.336% across policies.
Atomic accumulation is nondeterministic. This comparison cannot establish
optimizer or convergence equivalence. The arrays list output, input gradient,
then Q, K, V and output projection weights, RMS affine, gain, gate/up and
down gradients for each layer.

[Raw timings](activation_bench.json) contain four ordered blocks with
four-second pauses and eight replays per sample. Speedup is the median
of the four within-block ratios of arm medians. Both graphs keep their
inputs live and check the final replay against the initial forward.

Run from the repository root. The [baseline patch](activation_baseline.patch.gz)
reconstructs the pre-change implementation in a separate temporary copy.
The working snapshot already included saved activations on top of da1362a.

```bash
ref=$(mktemp -d)
cp -R rtx "$ref/"
gzip -dc docs/saved_glu/activation_baseline.patch.gz | (cd "$ref" && git apply -)
for case_name in glu encoder gqa; do
    python -m benchmarks.bench_saved_activations "$case_name" --reference-root "$ref"
done
python -m benchmarks.bench_saved_activations mlp
python -m benchmarks.bench_saved_activations mlp --overlap
python -m benchmarks.bench_saved_activations stack --reference-state recompute --overlap --reference-root "$ref"
python -m benchmarks.bench_saved_activations stack --reference-state recompute --overlap
python -m benchmarks.check_stack_gradients
```

## Matched packed encoder training

The [eight-seed follow-up](../qk_residual/README.md) adds four independent
seeds and a third Q/K backward policy. The output-only penalty against
input-saving shrank from +0.006141 to +0.000749 bits across all eight.

Each row averages four paired seeds, 841 through 844. Lower bits per masked
target is better. Common scoring switches all trained models to BF16 Q/K
and BF16 gated products. Native scoring keeps the training forward policy.
The last column shows the four paired changes under common scoring.

| Training policy | Common bits | Native bits | Δ common | Δ common by seed |
|---|---:|---:|---:|---|
| BF16 baseline | 1.400415 | 1.400415 | 0 | 0, 0, 0, 0 |
| Save MXFP8 product for down dW only | 1.401893 | 1.401893 | +0.001477 | +0.00376, −0.00251, −0.00213, +0.00679 |
| MXFP8 product forward and backward | 1.398624 | 1.398744 | −0.001791 | −0.00667, −0.00116, +0.00005, +0.00062 |
| MXFP8 Q/K, retain input | 1.398490 | 1.399906 | −0.001925 | −0.00607, +0.00050, +0.00055, −0.00268 |
| MXFP8 Q/K, reconstruct from output | 1.404632 | 1.406072 | +0.004216 | +0.00110, −0.00143, +0.01303, +0.00417 |
| MXFP8 product and Q/K, reconstruct from output | 1.400863 | 1.402472 | +0.000447 | −0.00262, −0.00210, +0.00354, +0.00297 |

The clearest caution is the [Q/K backward state](../qk_prologue.md).
With the **same packed forward**, reconstructing from output cost +0.006141
bits on average against retaining the input. Three seeds worsened. The
paired sample standard deviation was 0.005967. Retaining the input still
uses decoded Q/K in the RMSNorm projection. Replaying seed 843 for the Q/K
and combined rows reproduced every logged step and validation window.
The combined mean near zero does not establish equivalence or imply that
the two precision changes will cancel on another workload.

## Additional comparisons

**Native MXFP8 MLP, seed 841.** Recompute, saved BF16 and saved MXFP8
matched at every one of 2,048 logged step losses and gradient norms. All
three scored 1.386513 bits with native projections and 1.386258 with BF16
projections. Both saves start from the same packed forward result. This
checks the implementation on that recipe. It cannot establish that
quantizing a previously dense activation is lossless.

**Standalone SwiGLU, seeds 841 and 842.** With the same fused MXFP8 gate/up
projection, BF16 output and BF16 down projection, saving gate and up in
MXFP8 changed common loss from 1.396550 to 1.390973 bits. The paired
changes were −0.008364 and −0.002791. Native scoring went from 1.396734
to 1.391224. Only the saved preactivations changed. Both seeds improved,
but two runs per mode give limited evidence about the direction of the effect.

**SiTU, seeds 841 and 842.** These runs keep BF16 projections, cap gate
and up at 4 and 25, and compare within the SiTU recipe.

| Product policy | Common bits | Native bits | Δ common by seed |
|---|---:|---:|---|
| BF16 | 1.392201 | 1.392201 | 0, 0 |
| Save MXFP8 for down dW only | 1.389423 | 1.389423 | −0.006729, +0.001173 |
| MXFP8 forward and backward | 1.390062 | 1.390136 | −0.001684, −0.002595 |

Both seeds tolerated the rounded product. This small sample gives little
evidence that the soft caps themselves improve quantization tolerance.

## Protocol

The archive covers 37 runs and 75,776 updates, excluding the two replays.
The model has 40,261,520 parameters, 18 layers, eight bidirectional D64
heads, RoPE, learned Q/K gains and width-768 gated products. Each run used
8,388,608 FineWeb-Edu byte positions in 2,048 updates of 4,096 positions,
packed to a 1,024-token sequence bound. Masking dropped from 30% to 15%
during cooldown. The 256 fixed validation windows contain 157,071 masked
targets. The smaller 16-window checkpoints track the curve only.

All primary runs use BF16 projections, V and RTX attention. MXFP8 Q/K
uses the public row-scaled prologue and decodes before attention. This
isolates production of Q/K from low-precision attention arithmetic. FP32
master parameters, residuals and fused AdamW moments follow the byte-model
research recipe. The peak learning rate is 0.0004 and gradient clipping is
1. These experiments do not qualify the [production precision
policy](../../PRECISION_POLICY.md) or long-run convergence.

Each arm starts from the same parameter hash within a seed and consumes
identical inputs, positions, labels and sequence offsets. The runner checks
step losses and gradient norms and scans final parameters and AdamW moments
for nonfinite values. The report verifies stream digests, target counts and
scores from raw window totals. The independent training replicate is the
seed. Scoring more windows does not increase the number of training seeds.

## Reproduce

Use the [FineWeb-Edu preparation instructions](../byte_attention/fineweb/README.md).
The experiments used RTX 5090 GPUs with Torch 2.15.0+cu132. Choose an empty
run directory. Training refuses to overwrite a completed record.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0
run() {
    python -m benchmarks.train_saved_glu --corpus fineweb.npy --output runs/saved --seed "$@"
}
for seed in 841 842 843 844; do run "$seed"; done
run 841 --arms native_recompute native_mxfp8 native_bf16
for seed in 841 842; do
    run "$seed" --arms standalone_bf16 standalone_mxfp8
    run "$seed" --activation situ --arms bf16 saved glu
done
python -m benchmarks.report_saved_glu runs/saved --output runs/report
python -m pytest -q tests/test_saved_glu.py
```

[Summary and per-seed contrasts](summary.json) · [Raw step and validation records](records.json.gz).
Rebuild the summary without a GPU using
`python -m benchmarks.report_saved_glu docs/saved_glu/records.json.gz --output /tmp/saved-report`.
To recover exact experiment sources, apply one of the [primary](encoder.patch.gz),
[native](native.patch.gz) or [standalone and SiTU](additional.patch.gz)
patches to a clean tree at `da1362a4611f922c37076a61a3e1d225d004fce4`
with `gzip -dc <file> | git apply -`. The scripts evolved as more arms were
added. Each record includes source and corpus hashes. The final library
also includes validation and compilation fixes.
