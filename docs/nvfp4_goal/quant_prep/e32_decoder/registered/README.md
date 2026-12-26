# Reusable E32 backward for Torch 2.15

[The pass](../../../../../rtx/experimental_situ_inductor.py) moves the six-block [decoder experiment](../README.md) into RTX. It selects four [CuTe GEMMs](../../../../../rtx/kernels/situ_e32.py) at the matched sites. There is no process-wide replacement of the GEMM compilers. This is opt-in. The measurements below use HOME RTX 5090 GPU 0 unless marked GPU 1, with Torch 2.15.0+cu132 and CuTe DSL 4.9.

## Using the pass

Use 32 balanced H128 experts with D512, top four, 4,096 or 8,192 local tokens, square 16×16 weights, hidden route gradients, RHT16 and FP32 upstream gradients. Compile a static shape. All four gradients must be requested for this optimization. The ordinary operators still cover other shapes, eager execution and partial gradients.

```python
import torch
from rtx.experimental_situ_inductor import E32SiTUBackward, e32_schedule
from rtx.experimental_situ_moe import situ_eden_routed_experts

plan = e32_schedule(8192)
rewrite = E32SiTUBackward()

def experts(x, gate_up, down, ids, weights, inverse):
    return situ_eden_routed_experts(
        x, gate_up, down, (ids, weights, inverse),
        schedule=plan, rotation_size=16, square_weights=True, route_gradient="hidden",
    )

run = torch.compile(
    experts, fullgraph=True, dynamic=False,
    options={"post_grad_custom_pre_pass": rewrite, "triton.cudagraphs": False},
)
```

Alternatively, use the plan with [published_situ_experts](../../published/README.md) and the existing preparation tuner. The caller supplies current BF16 maxima after each update. Warm forward and backward on the intended stream before capture. The compilation counts on `rewrite` only count new rewrites. A fresh process can hit both graph caches without running the pass. The pass occupies one Inductor hook. Do not overwrite another pass required by the model.

The matcher checks both weight banks, the 512 signs, four scale grids, transpose layouts, products, restoration and route dependencies before touching a graph. Inductor still owns the seed vector. Each scale uses its original Philox counter. The restore vector uses the same FP32 multiply and division as the compiled control. Down dW overlaps the hidden product and derivative. Gate/up dW overlaps dX and token reduction. The explicit 8K plan also selects parallel dY preparation. There is no change to the optimizer.

## Isolated routed branch

The ratios compare MXFP8 or generic NVFP4 time to registered NVFP4 time. Both NVFP4 arms use the same forward schedule per comparison. The control deliberately uses the same dY tile as the registered arm. Each row includes preparation, two forward products, four backward products, route gradients and reduction with supplied assignments. Routing, shared experts and optimizer are outside these graphs.

| Weight preparation | Tokens | F / B / joint vs MXFP8 | Weakest F / B vs MXFP8 | F / B / joint vs generic NVFP4 |
|---|---:|---|---|---|
| [Fresh scan](fresh.json) | 4,096 | 1.113 / 1.154 / 1.137 | 1.111 / 1.152 | 0.968 / 1.092 / 1.044 |
| Fresh scan | 8,192 | 1.198 / 1.390 / 1.318 | 1.189 / 1.368 | 0.946 / 1.116 / 1.053 |
| [Current maxima](published.json) | 4,096 | 1.263 / 1.157 / 1.197 | 1.247 / 1.143 | 0.976 / 1.108 / 1.061 |
| Current maxima | 8,192 | 1.292 / 1.384 / 1.353 | 1.284 / 1.366 | 0.968 / 1.112 / 1.061 |
| [Fresh scan GPU 1](fresh_gpu1.json) | 4,096 | 1.110 / 1.153 / 1.135 | 1.104 / 1.142 | 0.971 / 1.110 / 1.055 |
| Fresh scan GPU 1 | 8,192 | 1.176 / 1.421 / 1.329 | 1.172 / 1.363 | 0.931 / 1.101 / 1.037 |

Backward and joint time improved in all 24 groups against generic NVFP4. Forward measured slower in all six comparisons despite the same schedule. Each observation alternates forward and backward on reused tensors, so the timings may include cache effects from the preceding backward. The experiment does not isolate the cause. Only 8K backward met 1.35× MXFP8. Both boards confirmed this. No change to the forward path is justified by this independent backward optimization.

Capture peak allocated bytes above the resident baseline increased by 1.125 MiB at 4K and 2.25 MiB at 8K over generic NVFP4. Avoiding the 4.5 or 9 MiB FP32 draw tensor per bank does not guarantee lower peak allocation. Independent peak lifetimes and graph pools matter.

## Six-block training

The [parent protocol](../README.md) includes the full 49.1M decoder, live routing, published summaries, clipping and the optimizer. Four 524-update runs used seed 731. We compared against generic NVFP4. The 8K baseline uses its original dY tile so the comparison includes the parallel dY choice. At steps 12, 140, 268, 396 and 524, model weights, optimizer state, summaries, RNG, histories and validation agreed exactly.

| Optimizer and tokens | Backward ms | Step ratio | Groups faster | Shift in setup peak |
|---:|---:|---:|---:|---:|
| [AdamW 4,096](decoder4.json) | 3.996 → 3.941 | 1.0049× | 4/4 | −4.00 MiB |
| [AdamW 8,192](decoder8.json) | 7.001 → 6.918 | 1.0077× | 3/4 | +3.76 MiB |
| [Muon 8,192](muon8.json) | 7.021 → 6.925 | 1.0046× | 4/4 | +2.25 MiB |
| [AdamW 8,192 GPU 1](decoder8_gpu1.json) | 6.837 → 6.752 | 1.0057× | 4/4 | −0.72 MiB |

These are small same-device changes. The whole-decoder harness uses the parent's C++ capture initialization on both arms. The layer checks use ordinary PyTorch capture. No new full-model MXFP8 comparison or convergence claim follows from these measurements.

## Integration checks

The [cold](cold.json) 8K layer compiled once. A [fresh process](reload.json) loaded both Inductor graphs with zero rewrites. Two outstanding forwards differentiated in reverse order, a discarded forward and two whole-layer CUDA Graph replays matched the control. The [operator tests](../../../../../tests/test_situ_inductor.py) also compare output and all four gradients on changing assignments, zero rows and new weights at both sizes. Unsupported schedules and partial gradients skip the rewrite. Torch 2.15 uses an unsupported FP8 multiplication inside its schema checker. The tests instead compare input bytes, tensor metadata, version counters and storage identities directly, alongside Torch's fake, autograd-registration and dynamic AOT checks.

## Reproduction

Use the parent environment and an idle GPU. The six-block harness needs the local byte shard and a C++ toolchain. The current-maxima comparisons read preparation choices from the matching device's archived tuner results. The fresh scan uses parallel down packing at 8K. Each layer comparison uses four interleaved groups with 16 replays per sample and four-second gaps. The decoder uses 32 consecutive updates per sample.

```bash
out=$(mktemp -d)
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH="$PWD"
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
python -P -m benchmarks.compare_situ_inductor "$out/fresh.json" --reverse
python -P -m benchmarks.compare_situ_inductor "$out/published.json" --published
python -P -m benchmarks.compare_situ_e32_decoder "$out/decoder4.json" --registered --tokens 4096 --control prior --reverse
python -P -m benchmarks.compare_situ_e32_decoder "$out/decoder8.json" --registered --tokens 8192 --control prior
python -P -m benchmarks.compare_situ_e32_decoder "$out/muon8.json" --registered --tokens 8192 --control prior --opt muon --reverse
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.compare_situ_inductor "$out/fresh_gpu1.json"
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.compare_situ_e32_decoder "$out/decoder8_gpu1.json" --registered --tokens 8192 --control prior --reverse
export TORCHINDUCTOR_CACHE_DIR="$out/inductor"
python -P -m benchmarks.check_situ_inductor_cache "$out/cold.json"
python -P -m benchmarks.check_situ_inductor_cache "$out/reload.json" --reload
python -P -m pytest -q tests/test_situ_inductor.py tests/test_situ_inductor_evidence.py
```
