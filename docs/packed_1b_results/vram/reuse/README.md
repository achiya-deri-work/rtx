# Reducing 1B MoE memory without recomputation

On GPU 0 the restored 51,200-token training run went from **31.210 to 26.561 GiB**. Free space increased from **152 to 4,912 MiB**. Median update time increased 0.43%. All changes are opt-in. There is no change to FP32 optimizer precision, the number of Sinkhorn iterations, activation precision, or gradient accumulation.

[Original profile](../README.md) · [Step statistics](steps.csv) · [Memory ledger](ledger.csv) · [Tensor owners](persistent.csv) · [Saved tensors](saves.csv) · [Capture details](captures.json) · [Routing checks](route_checks.csv) · [Per-step evidence](measurements.json.gz)

## Which bytes disappeared

| Change | Control MiB | New MiB | Saving MiB |
|---|---:|---:|---:|
| Routing graph reservations | 3,552 | 296 | 3,256 |
| Routing state across both shapes | 615.27 | 341.34 | 273.93 |
| Resident training data | 354.15 | 0 | 354.15 |
| Routed input saves inside the training graph | 1,350 | 337.50 | 1,012.50 |

The table mixes tensor sizes and reservations. The actual GPU 0 reservation reduction was 3,256 MiB routing, 880 MiB training and 624 MiB ordinary allocation segments. The training graph peak fell from 15.924 to 14.936 GiB. Segment rounding and workspace lifetimes explain why fewer saved bytes do not necessarily lead to an equal drop in device usage. At 2,048 tokens per expert, the staging buffer uses 532,800 pinned host bytes in addition to the CPU dataset. Validation remains resident on the device.

## Measured performance

Each row is one independent process and 80 updates from the same step-2,499 checkpoint on one RTX 5090. The first five updates are excluded from timing. Quantiles use 75 measurements, so p99 is the maximum. Compare within each GPU. Thermals and order can account for small differences. These measurements set a cost estimate and do not establish a speed advantage.

| Run | GPU | Changes | GiB used | Median ms | p95 ms | p99 ms | Tokens/s |
|---|---:|---|---:|---:|---:|---:|---:|
| vrbase | 0 | Control | 31.210 | 197.21 | 198.58 | 199.69 | 259,388 |
| vrstage | 0 | Routing and staging | 27.323 | 197.64 | 198.42 | 198.54 | 258,987 |
| vrall | 0 | Above plus separate token gather | 26.561 | 199.43 | 200.72 | 200.94 | 256,455 |
| vrfused | 0 | Above with indexed dW preparation | 26.561 | 198.05 | 198.97 | 199.23 | 258,395 |
| vrroute | 1 | Routing only | 27.753 | 191.65 | 193.25 | 193.66 | 266,895 |
| vrtoken | 1 | Routing plus separate token gather | 26.854 | 193.18 | 194.67 | 195.04 | 264,866 |
| vrfused1 | 1 | Routing plus indexed dW preparation | 26.837 | 192.10 | 193.48 | 193.75 | 266,243 |

GPU 0 validation changed from 0.108238 loss and 96.6623% accuracy to 0.109576 and 96.6234%. The initial routed IDs, round counts, loss and accuracy matched the archived control for every run. Gradient norms were already slightly different on the first update. No overflow repairs occurred. These short measurements do not establish long-run convergence or bitwise identity of complete training trajectories.

### Routing workspace

Use `from rtx.routing_workspace import serial_routing_workspace`. Enclose layer warmup, preparation and CUDA graph capture in a single `with serial_routing_workspace():` scope. Plans sharing that scope and the same device, submission stream and score shape share three graph arenas, the deterministic tie table and token IDs. Assignments, scores, loads and phases stay private. The graph and its plans retain their buffers for replay. Independent scopes have separate plan cache identities. The scope applies to fixed-shape hard routing, including the pooled hard assignment after per-sequence Sinkhorn used here.

**Replay all graphs from a shared lane serially on the original stream, even after leaving the scope.** Use separate scopes for concurrent callers. Manual CUDA graph replay does not re-enter Python to check that promise. Leave sharing disabled for unconstrained graph scheduling.

The six shared runs each checked 24 plans on three score sets against host-controlled execution of the same stages. All 55,296,000 IDs and all round counts matched. A separate test forced the late stage by holding proposals unchanged for 16 rounds and checked the real late repair body against sequential execution. Tests also cover simultaneous independent streams, capture, change of inputs, replay outside the scope and graph reset.

### Packed expert input

For optimizer-owned delayed NVFP4 SiTU experts, select `optimizer.enable_delayed_experts_(saved_input="token")` before tuning and compilation. The default remains `"slot"`. The token policy gets a distinct training tuning cache identity. Each compatible scatter writes one token-order payload and scale grid in addition to the expert-order forward operands, before releasing its registers. Only the token-order payload and scales survive into backward. The existing slot-to-token map addresses the input during expert-local rotation and dW operand preparation. Signs, rotation groups, random draws and the destination remain in slot order. The implementation does not quantize the input a second time.

The separate gather was simpler, but incurred another full write and read of expanded X. Direct indexing saved 1.39 ms on GPU 0 and 1.08 ms on GPU 1 against that version. The main path supports the existing 128-row and 64-row transpose schedules. A partial backward or a path without paired weight reuse can still use byte gathering. Top-1, non-scatter, grouped-scale and joint-scatter paths retain their previous storage. The policy is an explicit memory choice. A time-only tuner could otherwise discard it for a marginally faster, larger layout.

### Reproduce

For a new full run, pass `--serial-routing --stage-inputs --save-tokens` to [train_packed_batch](../../../../benchmarks/train_packed_batch.py). Each option is independent. CPU staging loads the verified data on the host, adjusts whole-sequence offsets there and copies one pinned batch into the existing captured arguments. A CUDA event protects host buffer reuse.

For the 80-step comparison use the original [continuation inputs](../README.md#evidence-and-reproduction), a fresh directory per arm with the same tuning cache, and the corresponding control signature. The profile harness fixes the selected panel schedules before applying the storage policy to isolate its cost. Normal training tunes with the requested policy from the start.

```bash
RTX_ROUTING_HARD_CACHE_ENTRIES=32 PYTORCH_ALLOC_CONF=expandable_segments:True \
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m benchmarks.profile_packed_batch \
  --work "$WORK" --previous "$PREVIOUS" --continuation "$CONTINUATION" \
  --out "$OUT" --joint --panels auto --backward 40 --inverse 2 --steps 80 \
  --vram --vram-share-route --stage-inputs --save-tokens \
  --signature "$CONTROL/signature.json"
```

Omit the three optimization flags for the control and omit the signature when making the initial control. The separate gather rows are intermediate build measurements. The final paired path always uses direct indexing. [Phase readings](phases.csv) and [graph reservations](graphs.csv) are available for every arm.

Targeted validation passed 69 tests covering byte round trips, H128/H256 gradients, index order and reversal, staging, shared graph lifetimes, late repair, adjacent SiTU kernels, and delayed publication and checkpoint recovery with Muon and AdamW. The complete repository test suite was not run.
