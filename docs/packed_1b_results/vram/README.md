# Where the 1B MoE uses VRAM

[Compact Sinkhorn history](sinkhorn/README.md) freed another 2 GiB on top of shared routing scratch, input staging and token-order expert saves.

[Follow-up with the implemented memory options](reuse/README.md) · [Interactive memory profile](index.html) · [Device ledger](ledger.csv) · [Allocation records](allocations.zip) · [Earlier compute profile](../profile_2048/README.md)

**Start with routing scratch.** At 51,200 tokens, 12 sequential layers reserved 12 independent copies of the same three routing workspaces for each of two shapes. A diagnostic using one set per shape saved **3,256 MiB** in those pools. The restored run went from **192 to 3,468 MiB free**. The other 20 MiB came from ordinary allocator variation. The production path is unchanged.

The next large savings require changes to what forward keeps alive. At the training graph peak **94.8%** of live requested bytes still belonged to saved forward tensors. Full FP32 optimizer state remains in all runs.

## Workload and scope

Seven disposable 36-update measurements on local RTX 5090s with PyTorch 2.15.0+cu132 and CuTe DSL 4.9. Each run used one GPU, the actual compiled masked-byte encoder, real training and validation inputs, captured forward plus backward, separate captured optimizer and validation, and no gradient accumulation. Model and routing code came from the local working tree based on `9b2f4c4`, including pending changes. These are short capacity measurements. They exclude checkpoint serialization, long-run allocator growth, and other applications taking VRAM after startup.

- 1,004,642,008 parameters, 98,672,344 active per token, width 1,024, 12 layers and 16 bidirectional heads of width 64.
- Four of 100 experts per token and one shared expert, all SiTU H256. Per-sequence Sinkhorn, then pooled QB and repair. The token count is 25 times the routed expert load.
- NVFP4 linears and experts, RMSNorm producer for QKV, QK normalization, FP32 RoPE, MXFP8 attention and dual packed weights. Full expert Muon, per-head QKV, AdamW for remaining parameters. All optimizer state is FP32.
- The 2,048 case uses 100 sequences of 512, attention in two groups of 50, joint dQKV, backward schedule 40, inverse schedule 2 and automatic expert panels. Smaller loads tune their own model shapes. Validation always uses 25 sequences.

## What scales with batch

Values in GiB after final validation, before the cache-release probe. Saved storage is part of the training pool. The live column counts allocations visible to PyTorch between replays. It overlaps the other columns.

| Tokens/expert | Sequences | Tokens | Saved | Training pool | Routing pools | Live | Device used | Free |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 25 | 12,800 | 3.80 | 4.20 | 1.05 | 10.89 | 15.86 | 15.50 |
| 1,024 | 50 | 25,600 | 7.61 | 8.04 | 2.39 | 11.13 | 21.32 | 10.04 |
| 1,536 | 75 | 38,400 | 11.41 | 12.03 | 3.23 | 11.25 | 26.30 | 5.06 |
| 2,048 | 100 | 51,200 | 15.21 | 16.04 | 3.47 | 11.38 | 30.80 | 0.56 |
| 2,048 restored | 100 | 51,200 | 15.21 | 16.04 | 3.47 | 11.38 | 31.17 | 0.19 |

Saved activations grow by **311.6 KiB per input token** across all layers. Another 25 sequences add about 3.80 GiB of saves alone. Even the shared restored run has less free space than that. At 512 tokens/expert the validation and training shapes match and routing plans are reused. At larger loads validation adds its own 1,080 MiB of routing pools. Shape-dependent reservation rounding also makes total growth uneven.

## Reconcile the full GPU

These rows are disjoint. Units are MiB. CUDA reported 32,110.94 MiB available capacity on this device. The outside-allocator row is the residual from CUDA free memory and PyTorch reservations. It can include the driver, loaded code, library allocations and other users of the device. The context-only sample already used 588.94 MiB.

| Reservation | Fresh | Restored | Fresh shared | Restored shared |
|---|---:|---:|---:|---:|
| Ordinary PyTorch segments | 10,062 | 10,442 | 10,042 | 10,422 |
| Training graph | 16,428 | 16,428 | 16,428 | 16,428 |
| Training routing graphs | 2,472 | 2,472 | 206 | 206 |
| Validation routing graphs | 1,080 | 1,080 | 90 | 90 |
| Validation graph | 326 | 326 | 326 | 326 |
| Optimizer graph | 360 | 360 | 360 | 360 |
| Outside PyTorch allocator | 810.94 | 810.94 | 810.94 | 810.94 |
| **Free** | **572** | **192** | **3,848** | **3,468** |

The entire 380 MiB fresh-to-resume difference was ordinary allocator reservation. Live ordinary allocations were identical at 9,733.62 MiB, leaving 328.38 and 708.38 MiB distributed within segments. The largest individual inactive ordinary blocks were 25 and 18.14 MiB. Calling `empty_cache()` released only 4 and 2 MiB overall. There were no allocator retries or OOMs. Captures keep private addresses reserved even when a pool reports zero active tensors.

### Persistent tensors

The fresh 2,048 capture had 11,650.77 MiB allocated between replays. The owner walk accounts for all but 0.51 MiB. These rows explain allocations *inside* the reservations above. Do not add them to those reservations.

| Owner | MiB | Lifetime |
|---|---:|---|
| FP32 masters | 3,832.30 | Persistent |
| FP32 Muon momentum | 3,828.00 | Persistent after first update or restore |
| AdamW first and second moments | 8.84 | Persistent |
| Gradients, mostly BF16 | 1,917.15 | Training pool, read by optimizer |
| Packed routed weights | 1,012.50 | Both orientations and scales |
| Other packed units and metadata | 59.95 | Shared experts and projections |
| Training routing state | 492.21 | Separate from graph scratch |
| Validation routing state | 123.06 | Separate from graph scratch |
| Training data resident on device | 354.15 | Full data segment, fixed across batches |
| RoPE tables | 15.63 | Training and validation |
| Remaining ordinary parameters, delayed peaks, inputs and other | 6.98 | Includes the unassigned fraction |

The full BF16 weight bank is already absent. The FP32 masters and optimizer state total 7.49 GiB. Splitting expert Muon changed graph reservation by only about 20 MiB in the [earlier direct comparison](../split_muon/README.md#memory). Saving activation memory has much more scope than trimming the 360 MiB optimizer workspace. The optimizer and training captures do communicate through the gradients, so arbitrary pool overlap could corrupt model updates.

### Setup and replay

On fresh initialization, device usage was 2.68 GiB after model construction, 7.44 after packing, 9.45 before training capture after releasing tuning cache, 25.51 after training capture, 26.90 after validation capture, and 30.64 after the first update. Momentum was materialized by that update. After restoration it existed before training capture. Peak allocator readings during warmup were 21.56 GiB fresh and 25.31 GiB restored. Resetting peak statistics before replay yields only about 11.73 GiB because the graph reuses addresses acquired at capture. A post-capture allocator peak alone substantially understates capacity requirements.

## Inside a training step

| Capture | Requests | Distinct starting addresses | Sum of requests, MiB | Peak live, MiB | Pool, MiB |
|---|---:|---:|---:|---:|---:|
| Training | 2,389 | 954 | 59,483.39 | 16,306.24 | 16,428 |
| Validation | 1,169 | 69 | 10,225.55 | 250.98 | 326 |
| Optimizer | 699 | 173 | 5,796.30 | 351.50 | 360 |

The sums count requested allocation sizes. They measure neither DRAM traffic nor concurrent demand. Each row covers its own graph and excludes routing subgraphs and ordinary storage. The three peaks occur separately. The training pool is just **121.76 MiB above its peak**. Reordering the same short-lived allocations within that pool has limited room.

1. The forward peak was 15,874.16 MiB. At the boundary 975 autograd saves referred to 891 unique storages. Of those, 667 newly retained training allocations cost 15,577.99 MiB. Existing parameters and buffer aliases are excluded.
2. The maximum came early in backward at event 1,452, inside the last routed expert block. [The SiTU adjoint](../../../rtx/experimental_situ_eden.py#L849) requested a 204,800 × 256 FP32 `dz` buffer of 200 MiB. The total at that point was **15,458.11 MiB saved, 796.60 MiB temporary and 51.53 MiB gradients**. SiTU accounted for 545.31 MiB of temporaries and generated Inductor code for 251.29 MiB. Removing only `dz` could save at most 200 MiB.
3. As backward progresses, layer saves are released and the gradients grow to 1,917.15 MiB. Those gradients occupy training addresses between steps. At the peak only 51.53 MiB of them are already live. Treating the entire gradient bank as a second 1.87 GiB saving at peak would double count reuse.
4. At snapshot time 120 cross-stream allocations totaling 2,025 MiB were pending release. Counting them through allocator completion produced the same peak for all seven captures. They are not another 2 GiB to subtract.

### What forward keeps

| Saved group | MiB/layer | MiB total | Share |
|---|---:|---:|---:|
| Two BF16 residuals and FFN normalized input | 300 | 3,600 | 23.1% |
| Routed BF16 gate/up preactivations | 200 | 2,400 | 15.4% |
| FP32 Sinkhorn history | 195.31 | 2,343.75 | 15.0% |
| MXFP8 QKV and scales | 154.69 | 1,856.25 | 11.9% |
| Routed packed X and scales | 112.5 | 1,350 | 8.7% |
| BF16 attention output | 100 | 1,200 | 7.7% |
| Packed QKV and O projection inputs | 56.25 | 675 | 4.3% |
| Shared BF16 gate/up preactivations | 50 | 600 | 3.9% |
| Router features and logits | 44.53 | 534.38 | 3.4% |
| Shared packed X and SiTU product | 35.16 | 421.88 | 2.7% |
| Routed packed SiTU product | 28.13 | 337.50 | 2.2% |
| QK normalization and softmax statistics | 12.5 | 150 | 1.0% |
| Assignment metadata, head and smaller tensors | varies | 109.24 | 0.7% |

The 3,600 MiB first row includes 2,400 MiB of residual streams and 1,200 MiB of normalized FFN inputs. Inductor reuses earlier outputs for some of these tensors. Classification uses the saved shape, dtype, storage identity and the compiled graph, since the original allocating operation may have a different role. The [full table](saves.csv) includes peak residency and the optimistic reduction from removing each entire group while keeping every other lifetime fixed. Those bounds are neither additive nor implementation forecasts.

## Which changes to try

### 1. Share hard routing workspaces within one serialized execution

[HardRoutingPlan](../../../rtx/_routing_hard.py#L354) allocates persistent scores, ties, token IDs, assignments, phase and loads, then captures three graphs for initialization, early repair and late repair. Per layer, the three training pools cost 122 + 42 + 42 MiB. The three validation pools cost 42 + 24 + 24 MiB. Each layer invokes the same stages at a different point in the same stream. The original experiment reused a separate arena per shape and stage across layers and kept every layer's mutable state independent. It reduced 72 private routing pools to six.

| Matched 36-update pair | Default | Shared | Difference |
|---|---:|---:|---:|
| Fresh device use, GiB | 30.800 | 27.601 | −3.199 |
| Restored device use, GiB | 31.171 | 27.972 | −3.199 |
| Routing scratch alone, MiB | 3,552 | 296 | −3,256 |
| Fresh validation loss | 3.015215 | 3.017187 | +0.001972 |
| Restored validation loss | 0.108223 | 0.108474 | +0.000251 |
| Restored validation accuracy | 96.6753% | 96.6461% | −0.0292 pp |

Both pairs matched the first training loss, accuracy, routing digest, repair rounds and expert panel schedules. After each shared run, all 24 plans were checked with their resident scores, random softmax scores, and a perturbation of those random scores. The conditional replay and a host-controlled loop calling the same compiled stages matched on **18,432,000 IDs across 144 comparisons**, with exact round counts. The checks address graph replay and scratch aliasing. They share the underlying math implementation. Maximum repair count was 12, below the switch to late repair. Gradient norms differed slightly on the first update, and the cause of later training differences has not been isolated.

For production, scope ownership to an explicitly serialized graph lifetime. Keep concurrent captures and replays isolated even when the original capture stream matches. Preserve storage until every referencing graph is destroyed. Test forced late repair, overlapping streams, repeated capture and destruction, validation interleaving, shape changes, restarts and multi-step gradient comparisons against repeat controls. Use matched full-step timing before changing defaults. That original diagnostic only overrode the plan constructor for a disposable process. The current profiling flag also shares immutable tables through the explicit [serial workspace](reuse/README.md).

### 2. Reduce FP32 Sinkhorn history while keeping exact arithmetic

[The transport function](../../../rtx/_routing_sequence.py#L108) saves two 51,200 × 100 FP32 matrices per iteration for five iterations in every layer. Each full matrix costs 19.53 MiB. Keeping one input per layer and rematerializing the ten states at backward time would reduce long-lived storage by **2,109.38 MiB** before reconstruction scratch. A full extra history for one layer costs 195.31 MiB. First try saving normalization factors or periodic FP32 boundaries, then compare replay cost. Preserve the order of reductions, hard assignments, gradients and stochastic state. The [old time profile](../profile_2048/README.md) put both directions of Sinkhorn together at 5.61 ms. That makes selective replay worth measuring, with no guarantee of the new step cost.

### 3. Retain one packed input per token

[Scatter](../../../rtx/kernels/situ_scatter.py#L44) quantizes once and writes identical codes and scales for each of four assignments. The expert GEMM wants consecutive rows in expert order. Backward needs the data, but could gather from token order using the existing permutation. Saving one payload per token takes **337.5 MiB across the stack instead of 1,350 MiB**. The gross difference is 1,012.5 MiB. The current layer can still need a 112.5 MiB expanded buffer. Try fusing the gather into backward preparation and compare throughput, L2 behavior and the actual peak. Do not change the block scales or rounding.

### 4. Selectively recompute the FFN norm or gate/up

Start with the 1,200 MiB of normalized FFN inputs. Reuse the residual and FP32 normalization statistics and recompute on demand for all consumers. Verify the compiled graph no longer saves the normalized value for the router or either expert path. Next compare recomputing BF16 gate/up, which holds 2,400 MiB routed plus 600 MiB shared. Preserve the original packed operands and rounding. One layer of intermediate scratch and extra GEMMs reduce the net benefit. Compare this with replaying the whole block only if smaller interventions are insufficient.

### 5. Smaller options

- The deterministic routing tie tensor and token vector are read-only for a fixed shape. Sharing those across the 12 layers could remove about **274 MiB** over both shapes. Keep mutable scores separate until lifetimes are proved.
- There are 354 MiB of resident training data. Staging bounded batches trades some of that for host traffic and synchronization.
- Validation still has a 326 MiB graph, plus 90 MiB routing scratch after sharing. Overlapping it with another arena must protect gradients, captured outputs and streams. Delaying validation capture alone will not reduce the eventual footprint if the graph stays resident.
- The observed training high water leaves little headroom for changes to the general allocator. Keep FP32 optimizer state. Defer lossy activation compression until the exact alternatives have measured costs.

## Evidence and reproduction

| File | Contents |
|---|---|
| [Scaling](scaling.csv) and [ledger](ledger.csv) | Device use, free space, high water and distinct reservations |
| [Phases](phases.csv) | Synchronized CUDA readings and interval peaks across setup, replay and cache release |
| [Persistent](persistent.csv) | Unique active allocation owners after optimizer capture |
| [Graphs](graphs.csv) and [captures](captures.json) | Capture totals, peak sites, pending frees and boundary counts |
| [Saves](saves.csv) | Retained storage and ideal single-group removal bounds |
| [Routing checks](route_checks.csv) | Scores case, plan, token count, exact IDs checked and round counts |
| [Allocation archive](allocations.zip) | Per-run owners, pool records, timeline, allocation intervals, schedules, signatures and step samples |

Run keys `ram512` through `ram2048` identify fresh controls. `mem1` is the restored control. `ramproof` and `restored` are the respective sharing experiments. The restored control predates the validation plan owner hook. Its 123.58 MiB unattributed includes validation state. It uses the first backward allocator stack to identify the boundary. Both methods yield the same saved byte total. The archive replaces raw addresses with local allocation slots. Event ordinals are local to a graph. End marks a free request and complete marks allocator completion, with the end-of-trace sentinel for missing events. This is a lifetime reconstruction from capture, not a hardware trace of memory accesses during replay.

Use the matching 1B data, manifests, optimizer schedule and checkpoints. Run each probe in a new process with its own output directory. Copy the matching tuning cache into its `nv-cache` subdirectory first. The restored probe requires the continuation work directory and data. A fresh probe uses the original work directory and the corresponding first segment as `--previous`. The continuation reference remains the 2,048 run. For 512 omit the explicit backward and inverse overrides. To check sharing at 2,048, add `--vram-share-route --signature "$CONTROL/signature.json"` in a new output directory after the control.

```bash
python -m benchmarks.profile_packed_batch --work "$WORK" --previous "$PREVIOUS" \
  --continuation "$CONTINUATION" --out "$ROOT/ram2048" --fresh \
  --joint --panels auto --backward 40 --inverse 2 --steps 36 --vram

python -m benchmarks.report_packed_vram "$ROOT" "$REPORT" \
  ram512=512 ram1024=1024 ram1536=1536 ram2048=2048 \
  mem1=2048 ramproof=2048 restored=2048
```

Use only trusted local PyTorch allocator snapshots. The report can process a subset of the listed runs. Raw memory snapshots, model parameters, token data and checkpoints are excluded from this report.
