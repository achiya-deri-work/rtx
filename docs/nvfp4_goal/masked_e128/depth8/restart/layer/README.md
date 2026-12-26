# E128 routing inside a SiTU layer

The [experimental E128 router](../../../../../../rtx/experimental_e128.py) reproduces the learned routing policy of the [331M bidirectional encoder](../../README.md). A layer owns its routing parameters and scheduling policy. Other layers keep their existing behavior.

## Use

Install the router before constructing the optimizer, compiling the model or taking an inference snapshot.

```python
import torch
import rtx
from rtx.experimental_e128 import E128Router

moe = rtx.BalancedMoE(
    768, 128, 128, top_k=4, shared_hidden_features=512,
    backend="nvfp4_situ_eden", situ_route_gradient="hidden",
    situ_rotation_size=16, situ_square_weights=True,
    situ_shared_rotation_size=16, device="cuda", autotune="off",
)
moe.router = E128Router(768, device="cuda")
x = torch.randn(64, 512, 768, device="cuda", dtype=torch.bfloat16)
y = moe(x)

with rtx.inference(moe) as frozen:
    frozen(x)
    predict = torch.compile(frozen, fullgraph=True, dynamic=False)
    output = predict(x)
```

- Use 64 consecutive, unpadded 512-token samples, contiguous BF16 on SM120. The flat view `[32768, D]` has the same ordering. The layer rejects other batch shapes and explicit sequence offsets. A flat tensor cannot communicate different boundaries.
- Each sample gets five Sinkhorn iterations. Four parallel pools of 16 samples each run one price update and exact repair. Each token selects four different experts. Each expert gets 256 assignments per pool, or 1,024 in one aggregate bank. Assignment can depend on other samples within a pool.
- The scalar gain and bias are learned. The effective bias is `score_bias - 2` before log-sigmoid. The new projection uses FP32 truncated normal with standard deviation 0.02, bounds ±0.04 and a final BF16 cast. The router schedule is fixed. Expert tuning stays separate.
- For existing weights from this policy, `E128Router.from_router(moe.router)` shares all four original parameters, including any zero projection. It preserves the stored bias value. Switching from an unshifted policy changes the effective logits and assignment rule. Strict module checkpoints include the policy identifier. Recreate the same router before loading.

## Smaller inference batches

The original training router stays fixed at 64 samples. For a separate inference snapshot, choose a power-of-two batch from 1 to 64 before warming. This example keeps the existing packed weights and replaces only the copied router.

```python
with rtx.inference(moe) as frozen:
    frozen.router = frozen.router.for_inference(batch_size=8)
    sample = x[:8]
    frozen(sample)
    predict = torch.compile(frozen, fullgraph=True, dynamic=False)
    output = predict(sample)
```

The router copies all learned parameters and preserves the bias shift. At 16, 32 and 64 samples it balances independent 16-sample pools. Smaller batches form one pool of real samples, so the other examples in a request can affect assignments. Keep the router and shape fixed for the lifetime of a compiled or captured callable. The inference batch choice belongs to the deployment configuration. Reapply it when constructing a new snapshot.

## What passed

[AdamW](adamw742.json) and [Muon plus AdamW](muon742.json) each trained to update 105 with benchmark routing, saved to disk and continued to 198. A fresh process restored the file with an E128Router on each of the eight expert banks. The restored and uninterrupted graphs matched all 93 further loss, masked accuracy and gradient norm readings. Both snapshots also matched the [earlier restart](../README.md) byte fingerprints for parameters, packed weights, optimizer state, model buffers and random generators.

| Seed 742 | Step 105 validation loss | Step 198 validation loss | Step 198 accuracy |
|---|---:|---:|---:|
| AdamW | 1.245697 | 0.786638 | 76.584% |
| Muon plus AdamW | 1.894088 | 0.923963 | 72.529% |

The restart uses the packed benchmark optimizer, expert weights and graph setup. The [separate layer tests](../../../../../../tests/test_e128_layer.py) run ordinary BalancedMoE with D768, H128 and one H512 shared expert. They check transport independence, exact loads, forward values and every gradient against the standalone route with identical random state. A frozen snapshot matches the live module in eager and fullgraph Inductor execution, including CUDA graph replay with changed inputs. The inference test bounds tuning to two trials.

These checks establish compatibility. The [three-seed throughput numbers](../../README.md) belong to the packed training harness. The [earlier router ablation](../../../../bidi_phases/pools/conditioning/README.md) measured +0.72% AdamW and +0.89% Muon for the combined bias and one-price policy in a four-block encoder. Bias alone mainly improved validation error.

## Reproduce

Use the [training environment](../../protocol.md) and a new output path. Use GPU 0 for AdamW and GPU 1 for Muon.

```bash
export CUDA_VISIBLE_DEVICES="$i" PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3 MAX_JOBS=2
python -P -m benchmarks.check_deep_e128_restart "$i" "$out" --layer-router
python -P -m pytest -q tests/test_e128_layer.py tests/test_deep_e128.py
```
