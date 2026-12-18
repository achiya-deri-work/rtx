# Tuning saved products in MXFP8 MLP training

18 December 2026 · two local RTX 5090s · Torch 2.14.1+cu132 · SM120

**Keep recomputation as the default for this encoder.** After tuning for
graph replay it took 7.828 ms for forward and backward across four layers.
Saving the MXFP8 product took 7.936 ms and kept another 49.5 MiB live.
For workloads that already retain the product, fusing its decode into
down dW preparation saved 0.142 ms and 11.6 MiB of peak allocation on
the graph-tuned schedule.

## What changed

The input, gate/up weights and down weights remain BF16. With
`backward_state="mxfp8"` each saved row has one E8M0 scale per 32 E4M3
features. Down dW needs blocks of 32 **tokens**. Reusing the row scales
after a transpose would give the wrong answer. The new kernel reads the
packed product, rounds the decoded value to BF16 in registers, computes
the new scales and writes the existing down dW operand buffers. Other
thread blocks in that launch prepare the transposed upstream gradient.
The GEMM and its FP32 reduction are unchanged. Gate/up still reruns for
the derivative.

First-hit and offline training now time the requested saved-state path.
Their observations and winners distinguish recomputation, saved BF16 and
saved MXFP8. Eligible plans compare separate decode and fused preparation
with four- and eight-way split reductions, overlapping and serial execution.
The caller controls storage. A deployment requiring recomputation can keep
its existing cache. See the [API and fallback conditions](../mxfp8_mlp.md).

On the original overlapping encoder schedule, Nsight Systems recorded
206 → 202 kernels. Four standalone decodes totaling 0.132 ms disappeared.
Four fused launches totaled 0.170 ms, including both operand preparations.
Summed MLP quantizer time fell from 0.724 to 0.671 ms. Kernel times overlap.
The end-to-end results below come from separate uninstrumented runs.

## Paired measurements

All rows use paired CUDA graph replays of full forward and backward.
Each arm has 16 samples across ABBABAAB, BAABABBA, BAABABBA, ABBABAAB
with four seconds between groups. Times are pooled medians. Speedup is
the reciprocal of the median of four within-group B/A ratios. The two
estimators need not agree exactly. The clocks were uncontrolled.

For the following pairs **A uses separate decode and B fuses it**.
Each pair holds the rest of the schedule fixed. The four-layer mixed
encoder packs 16 images, 16,384 tokens, MHA64, width 512 and hidden width
768. All three MLP stages prepare their operands before the GEMM.

| Workload | GPU | A ms | B ms | Speedup | Recorded run |
|---|---:|---:|---:|---:|---|
| Mixed images, unsplit, overlapping | 0 | 8.417 | 8.118 | 1.036× | pair |
| 16 × 256, unsplit, overlapping | 0 | 1.915 | 1.883 | 1.017× | small |
| Packed causal GQA128, 8 Q / 2 KV heads | 0 | 19.813 | 19.596 | 1.014× | text |
| Mixed images, unsplit, serial | 0 | 8.681 | 8.611 | 1.009× | serial |
| Mixed images, eight splits, serial | 1 | 7.976 | 8.049 | **0.991×** | split |
| Mixed images, four splits, overlapping | 1 | 8.082 | 7.940 | **1.019×** | graph-decode |

The serial eight-split case lost in all four groups. Keep separate decode
as a real candidate. Fusion removes the intermediate but also changes
how the serial down backward prepares its operands. The extra 24 MiB
BF16 product per layer is temporary. Its elimination saves less than
24 MiB at peak because other tensors are live at different times.

For the next pairs **A saves MXFP8 and B recomputes**. Both arms had
independent eight-trial searches on GPU 1 with BF16 dW alternatives
disabled. Each selected config was installed as a fixed schedule before
compiling the stack. The first two rows used direct first-hit selection.
The last row measured candidates under outer graph capture. No live
selection or compilation is included in replay latency.

| Selection | Layers | A ms | B ms | B speedup | Recorded run |
|---|---:|---:|---:|---:|---|
| Direct | 4 | 8.066 | 7.802 | 1.035× | matched |
| Direct, diagnostic | 12 | 24.402 | 23.654 | 1.031× | deep-diagnostic |
| Graph replay | 4 | 7.936 | 7.828 | 1.014× | graph-matched |

First-hit picked serial eight-way fused preparation. Tuning for graph
replay picked overlapping four-way fused preparation. Both recompute
winners used four splits. Across four qualification rounds the isolated
MLP went from 2.119 to 0.677 ms with saved products and 2.337 to 0.656 ms
with recomputation, each relative to its own untuned on-chip schedule.
Most of this gain comes from prequantization and reduction scheduling.
The existing joint recompute kernel that also emits both derivative
layouts took 0.740 vs 0.711 ms with four splits, and 0.701 vs 0.669 ms
with eight, in a separate direct screening run. Those short timings
support retaining the existing option without extending it to saved state.

| Compiled allocation above warm baseline | Live after forward MiB | Peak MiB |
|---|---:|---:|
| 4 layers, graph-tuned saved with separate decode | 477.5 | 570.1 |
| 4 layers, graph-tuned saved with fusion | 477.5 | 558.5 |
| 4 layers, graph-tuned recompute | 428.0 | 533.0 |
| 12 layers, direct-selected saved with fusion | 1432.5 | 1513.5 |
| 12 layers, direct-selected recompute | 1284.0 | 1389.0 |

These are incremental PyTorch allocations in warmed compiled calls.
Persistent runner workspaces, graph pools and the process footprint are
outside this comparison. The [original stack study](README.md) describes
the input lengths, attention policy and audit.

## Numerical limits

Raw dW inputs and scales matched the existing quantizers byte for byte on
MMA128 and row-major layouts. Eager and compiled isolated MLP outputs and
all three gradients matched exactly for the tested serial and overlapping
controls. The largest relative L2 across the 32 direct and graph search
trials was 0.018% against the independent FP32 reference with explicit
per-GEMM MXFP8 rounding.

The stack includes nondeterministic attention backward. On the first
12-layer comparison a repeat of the recompute arm alone reached 10.48%
relative L2 for one gradient, above the 10% screening threshold. Its
forward output matched exactly. The profiler now records all repeats
before reporting a screen failure. In the follow-up, the median worst
gradient over 12 comparisons was 6.73% within saved, 7.16% within
recompute and 6.66% between them. The largest error was 9.34%. Treat the
12-layer timings as diagnostic. The graph-tuned four-layer comparison
had medians of 2.62%, 2.47% and 2.11% respectively. This measures
synthetic step behavior. It does not establish model convergence.

## Reproduce

The [compressed evidence](saved_mlp.json.gz) contains timings, replay
errors, the initial 12-layer screen failure, trace events, trial outcomes,
selected configs and source hashes. The tests used isolated copies of
249d1ca with the local activation work. The source snapshots named
`tree`, `tune` and `final` correspond to the initial fixed schedules,
first-hit comparison and graph-tuned comparison. The early measurements
precede versioning the private forward schema and handling invalid scale
code 255 explicitly. The final controls use the updated kernel.

Run from the repository root on a compatible GPU. Use fresh processes
for the two paired runs.

```bash
python - <<'PY'
import gzip, json
from pathlib import Path
with gzip.open("docs/transformer_stack/saved_mlp.json.gz") as f:
    schedules = json.load(f)["searches"]["search4"]["schedules"]
out = Path("saved-mlp-schedules")
out.mkdir(exist_ok=False)
for name, config in schedules.items():
    (out / (name + ".json")).write_text(json.dumps(config))
PY
python -m benchmarks.profile_transformer_stack --compare reblock \
  --mlp-config saved-mlp-schedules/separate.json --output decode.json
python -m benchmarks.profile_transformer_stack --compare recompute \
  --mlp-config saved-mlp-schedules/mxfp8.json \
  --candidate-config saved-mlp-schedules/recompute.json --output storage.json
```

To retune, use a fresh process and output directory per storage mode.
The direct search used `autotune="balanced"` and the same policy.
The graph search used the following setup.

```python
import torch, rtx
torch.manual_seed(75)
layer = rtx.MXFP8MLP(512, 768, device="cuda", backward_state="mxfp8")
x = torch.randn(16384, 512, device="cuda", dtype=torch.bfloat16)
policy = rtx.AutotunePolicy(max_trials=8, max_seconds=90, warmup=2,
    samples=5, calls_per_sample=3, confirmation_repeats=1,
    finalist_rounds=0, allow_bf16_dw=False)
layer.autotune_(x, tuning_policy=policy, measurement_mode="outer_capture",
                qualification_rounds=4, output_dir="mlp-trials")
print(layer.tuning_result.config.to_json())
```
