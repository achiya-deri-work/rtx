# D1024 training with tuned QKV, output and SiTU layers

The eight-block, 96,751,616-parameter bidirectional masked-byte model cleared 1.25× MXFP8 on every measured group. This extends the [D512 integration test](../stack/README.md) to width 1,024 with 16 heads of 64 and SiTU hidden width 2,560. Results are for seed 741. The multi-seed qualification remains separate.

| Optimizer | MXFP8 ktok/s | NVFP4 ktok/s | Wall speed | Minimum | MXFP8 loss / accuracy | NVFP4 loss / accuracy |
|---|---:|---:|---:|---:|---:|---:|
| [AdamW](adamw.json) | 360.4 | 531.3 | 1.474× | 1.473× | 0.49910 / 85.08% | 0.52178 / 84.73% |
| [Muon + AdamW](muon.json) | 255.1 | 326.2 | 1.279× | 1.276× | 0.44076 / 86.90% | 0.46262 / 86.30% |

The measurements include forward, backward, clipping, optimizer and training metric readback. They exclude validation, tuning, graph setup and pauses. Each arm trained 1,500 updates at 16 × 512 tokens, with 12 startup updates and four balanced groups of four 93-step windows per arm. Groups alternate ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with the arm order reversed for AdamW and four seconds between groups. Throughput uses the median of all 16 window times. Wall speed is the median of within-group ratios. Validation uses 19,712 masked targets. BF16 attention, RMS prenorm, QK RMSNorm, FP32 rotary tables and tied embeddings remain fixed.

Both arms reproduced **every archived loss, accuracy and gradient norm** and all native and common validation readings for their own precision. The NVFP4 loss penalty remains at equal data. Source schedules and archived histories come from [AdamW](../d1024/adamw741.json) and [grouped Muon](../refresh/confirm1024/muon741.json). Incremental allocation peaks during setup were 4.02 / 3.65 GiB for MXFP8 / NVFP4 AdamW, and 3.29 / 2.97 GiB for Muon. The two arms share a process. Allocator reuse and construction order affect those numbers.

## What the tuner chose

Each card searched 32 schedules for each role. The K512-specific pipeline search stays disabled. QKV and O both compare keeping BF16 references with preparing gradient operands during forward. The two columns on the right measure a separate full training replay per candidate. Times are in µs. F and B are separate phase measurements, so they need not sum to a full replay.

| GPU and role | Added forward | Saved backward | Joint with BF16 | Joint with preparation | Choice |
|---|---:|---:|---:|---:|---|
| 0 QKV | 8.616 | 16.703 | 241.502 | 241.120 | Prepare |
| 0 O | 8.027 | 3.214 | 90.157 | 95.988 | BF16 |
| 1 QKV | 8.836 | 17.114 | 227.671 | 224.377 | Prepare |
| 1 O | 6.146 | 8.205 | 86.686 | 83.779 | Prepare |

The accepted choices each saved more backward time than they added in forward when replaying identical dX, dW and launch order. GPU 1 O compares with a matched BF16 schedule, which also improved over the original BF16 selection of 91.977 µs. GPU 0 O lost the initial comparison before a matched evaluation was needed. Its row compares independently tuned plans, so the backward difference there cannot be attributed to preparation alone. GPU 0 QKV won the joint measurement by only 0.16%.

Both cards chose the same SiTU schedule with paired stores, joint packing and dW first on both products. All 24 bindings reloaded in a new process with zero search or projection qualification trials. Checkpoint restoration reproduced validation at 1,500 and the uninterrupted state, CUDA RNG and eight additional training readings through 1,508. The extra steps replay the first eight training batches. Inference used the restored step 1,500 weights. The 24 modules' BF16 weights occupied 184 MiB and their packed weights and scales occupied 51.75 MiB. Live and packed logits matched exactly within eager and within fullgraph execution on two different held-out batches, including CUDA graph replay. A second snapshot reused all 16 inference observations.

## Which forward work pays for itself?

[All five schedules](saves.csv) · [AdamW trials](adamw.saves.json) · [Muon trials](muon.saves.json)

We changed only whether QKV and O prepare their backward operands during forward. The four tuned arms kept the same forward tile, dX, dW, launch order and SiTU schedule. A fifth arm used the older schedules for comparison. Each cell below is the median wall time in ms per complete training update.

| Optimizer and card | Older schedules | Neither | QKV only | O only | Both | Both vs QKV only |
|---|---:|---:|---:|---:|---:|---:|
| AdamW, GPU 0 | 15.992 | 15.377 | 15.376 | 15.379 | **15.263** | +0.71% |
| Muon, GPU 1 | 25.252 | 25.182 | 25.112 | 25.171 | **25.045** | +0.18% |

Both beat QKV alone in four of four groups on each card. Adding O to QKV cost 53 µs forward and saved 133 µs backward on GPU 0. On GPU 1 it cost 53 µs and saved 95 µs. Phase medians sample the final step of each window. Full-update times average all 32 steps. The incremental benefit depends on which other operands are prepared. The optimizer and card vary together, so these results cannot isolate an optimizer effect.

Each arm replayed 524 updates, including 12 startup steps. All ten arms reproduced their original losses, accuracies and gradient norms. Validation, optimizer state and CUDA RNG matched across schedules at steps 12, 140, 268, 396 and 524. Every pair ran the four alternating orders with four seconds between groups.

## Recovering a missed schedule

The [original GPU 0 search](retry/observations.jsonl) measured the prepared O backward schedule in two individually stable series. The combined series drifted by 4.41%, above the 3% limit. Its 55.005 µs median was ineligible. Explicit backward refinement now gives one such configuration priority for fresh timing within the added trial budget when every series beat the incumbent. It receives no extra priority after a second unstable observation. Fresh searches, normal cache hits, joint qualification and the matched backward requirement are unchanged.

[Refinement trials](retry.json) used independent copies of that same 32-trial cache and synthetic BF16 operands of the same shape. Each search extended to 34 trials, one additional trial per save policy, plus any needed joint checks. The control used the previous proposal order. After warming both paths we interleaved 16 searches per arm in four groups with four-second gaps.

| Search order | Revisited the missed schedule | Eligible on retry | Selected prepared O | Median extension | Median reload |
|---|---:|---:|---:|---:|---:|
| Previous | 0/16 | — | 0/16 | 0.840 s | 8.81 ms |
| Priority retry | 16/16 | 14/16 | 5/16 | 1.022 s | 8.95 ms |

All reloads reproduced the selected schedule with zero trials. Two retries remained unstable, two lost the backward search, five lost the joint comparison and two missed the matched backward savings requirement. This is a repeatability check on one cached search with a fixed trial budget. It does not establish a win at equal wall time or across other shapes. Do not force prepared O by default.

## Reproduction

Use the [D512 environment and data](../stack/README.md#reproduce) and a fresh directory in `work`. Keep the training and restart processes separate. Run the following once for each optimizer with GPU 0 for AdamW and GPU 1 for Muon.

```bash
python -P -m benchmarks.check_dense_eden_stack "$opt" "$work/$opt" --width 1024
python -P -m benchmarks.restart_dense_eden_stack "$opt" "$work/$opt" --width 1024
```

Audit the archived results with `python -m benchmarks.report_dense_eden_stack --width 1024`. To evaluate new runs add `--out "$work/report" "$work/adamw" "$work/muon"`. The report checks the historical GPU identities, archived trajectories, source plan digests, group timing ratios, chosen schedules, continuation and inference records. Run the offline regression tests with `python -m pytest -q tests/test_dense_eden_stack.py`.

For the five-way comparison run `python -P -m benchmarks.compare_dense_eden_saves "$opt" "$work/$opt" --width 1024` per optimizer. Place each resulting `saves.json` under `$work/report/$opt.saves.json` and run `python -m benchmarks.report_dense_eden_saves "$work/report"`. This check uses the archived schedules and trajectories. To repeat the cache experiment on GPU 0 use `python -P -m benchmarks.refine_dense_eden_stack "$work/retry"` with a fresh output directory.
