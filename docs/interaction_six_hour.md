# Six-hour autotuning study, December 23

**No new joint mutation qualified for promotion.** The clearest local win came from widening the down-projection quantizer in one on-chip MLP. A prequantized schedule for the same workload was much faster. Keep the deployment comparison and spend the next search budget on schedule families before fine tuning their individual settings.

[Per-seed timings, control IDs, workloads and screening counts](interaction_six_hour.json) · [Replay driver](../benchmarks/cohort_recheck.py) · [Read-only analysis](../benchmarks/cohort_evidence.py)

## Discovery

The two RTX 5090s and the 5060 and 5070 laptops completed 971 model and effort runs across 308 model IDs. The collection was time limited. The 29,532 trials include 15,286 eligible timings, 13,039 early screens, 1,166 unstable timings, 39 correctness rejections and two compile errors. The 15,164 attention records are separate. No fused block panel was collected.

For two edits A and B, a negative interaction means that the joint latency is below A + B − parent. Both edits can still be individually bad. Of 242 negative interactions, only 40 beat the fastest of the parent and either edit on average. The screen instead compares the pair with that fastest alternative in **each** timing order.

| Component | Valid of 639 attempted contrasts | Negative interaction | Faster on average | ≥1.015× on average | ≥1.015× both orders |
|---|---:|---:|---:|---:|---:|
| Dense and shared MLP | 285 | 138 | 34 | 10 | 2 |
| Routing | 170 | 66 | 6 | 2 | 0 |
| Experts | 141 | 38 | 19 | 4 | 0 |
| Total | 596 | 242 | 59 | 16 | 2 |

Both survivors were in the training split. The validation and test splits had 53 and 54 valid contrasts respectively. No pair there cleared both orders.

A separate search stream proposed 4,277 grouped mutations. Of the 2,349 with eligible parent and child measurements, 111 reached 1.015× and 1,232 cost more than 1.015× their parent's time. Of 121 search winners, 81 had paired confirmation against that parent. Thirteen passed the threshold initially and in every paired round. Twelve came from training and joined the two factorial leads. The validation winner stayed out. A search winner can still lose at deployment.

## Fresh checks

We used new synthetic training inputs, a random arm order followed by its reverse, and up to 16 seeds for 12 complete timing blocks. Each block averages the two median latencies per configuration and compares the full edit with the fastest other legal configuration for that seed. Controls include every legal proper subset, plus other CuTe thread counts for metadata. A screen-only, unstable or ineligible measurement discards the entire block. The table reports medians of within-seed ratios. Higher is better.

| Case | Original GPU | Edit | vs parent | vs fastest control | Blocks ≥1.015× | Limitation |
|---|---|---|---:|---:|---:|---|
| 372 | 5060 Laptop | Down vector and load width | 1.057× | 1.034× | 9/12 | Faster schedule available |
| 268 | 5070 Laptop | Gate quantization vector and warps | 0.983× | 0.948× | 1/12 | |
| 188 | 5060 Laptop | Shared gradient launch and vector | 0.998× | 0.997× | 1/10 | Too few stable blocks |
| 21 | 5090 #0 | Sharded columns | 1.097× | 0.988× | 0/12 | |
| 115 | 5090 #0 | Forward column ownership | 1.020× | 1.008× | 0/12 | |
| 199 | 5090 #0 | Metadata backend and threads | 1.131× | 1.000× | 2/12 | Duplicate subset |
| 213 | 5090 #0 | Metadata backend and threads | 1.303× | 1.001× | 2/12 | Duplicate subset |
| 216 | 5090 #0 | Split reduction | 1.048× | 0.997× | 0/12 | |
| 133 | 5090 #1 | Shared gradient launch and vector | 1.016× | 1.005× | 0/12 | |
| 239 | 5090 #1 | Prequant tile and stages | 1.047× | 1.000× | 0/12 | Illegal subset |

The 5070 laptop became unreachable after the first retrieved replay. Cases 77, 167, 168 and 173 lack original-device results. Their diagnostic 5090 replays reached 0.976×, 1.008×, 0.998× and 1.000× against the strongest available controls. No retrieved routing candidate changed any hard expert assignments relative to its parent.

We use a one-sided exact sign test for the chance of reaching 1.015× against the strongest control, with a null probability of at most one half. Holm correction covers all 14 nominations at 5%. Missing cases, fewer than 12 valid blocks and incomplete factorials count as p = 1. Six original-device cases had complete evidence. Case 372 had raw p = 0.073 and adjusted p = 1. The seeds share a process and GPU, so correlated clock fluctuations can affect this diagnostic. These are component measurements. They establish neither model throughput nor convergence.

## Transfer and deployment

- **372** uses 8,192 rows, width 256 and hidden width 1,024. Increasing the down quantization vector from 4 to 32 and the load width from 16 to 64 bits reached 1.036× against the fastest subset on 5090 #1 in a separate replay, with 12/12 blocks clearing the threshold. The original 5060 thorough search retained the prequantized incumbent at 2.199 ms. Extensive search deployed another prequantized schedule at 1.850 ms. These historical times come from different runs.
- **268** uses 1,024 rows, width 1,024 and hidden width 4,096 with saved MXFP8 activations. Reducing the quantizer vector from 8 to 4, load width from 128 to 16 bits and warps from 8 to 4 reached 0.988× against the strongest subset on 5090 #0. The 5060 supplied only five stable blocks.
- **199 and 213** isolate a useful backend choice. Moving metadata from Torch to CuTe helped substantially. Selecting 256 threads barely mattered against the other CuTe settings. Torch ignores that coordinate, so its thread-only subset duplicates the parent.

We timed the proposed schedules against the same-shape search winners on 5090 #1, with each comparison in the same mirrored blocks. The four held-out workload definitions were absent from training. The matrix sizes for 10, 122 and 208 also occurred in training with the opposite backward state. Case 142 had unseen matrix sizes. These are targeted diagnostics and do not enter the 14 tests.

| Donor | Target | Split | Rows × width × hidden | vs parent | vs target winner |
|---|---|---|---|---:|---:|
| 372 | 372 | Original shape, extensive deployment | 8192 × 256 × 1024 | 1.139× | 0.322× |
| 372 | 122 | Validation | 8192 × 512 × 2048 | 1.132× | 0.265× |
| 372 | 208 | Test | 2048 × 512 × 2048 | 1.217× | 0.251× |
| 268 | 10 | Validation | 1024 × 512 × 2048 | 0.993× | 0.821× |
| 268 | 142 | Test, edits reapplied to winner | 3072 × 256 × 512 | 0.991× | 0.991× |

Case 142 could not use the unchanged donor schedule because the replay required two legal distinct endpoints. Case 1142 applies the edits to the target winner instead. Case 1372 adds the extensive deployment control to case 372. On the 5090 the control took 0.258 ms against 0.802 ms for the edited on-chip schedule.

The first 5060 attempt at 1372 hit a PyTorch allocator assertion during CUDA graph capture and supplied no results. The retry released the previous evaluator and collected unused graphs between seeds, outside the timed regions. Only 4 of 16 blocks passed all timing checks, so the median 0.332× against the prequantized control is descriptive. All four ratios fell between 0.310× and 0.360×. The retry does not change the original 372 nomination test.

### Four additional matrix sizes absent from training

We checked the matrix dimensions across both backward states before running these transfers. The target search winner comes from the original cohort, sometimes on another GPU. All ratios compare schedules measured together on the indicated 5090. Each row has 12 stable blocks.

| Target | GPU | Rows × width × hidden | vs parent | vs strongest control | Blocks ≥1.015× |
|---|---|---|---:|---:|---:|
| 196 from 372 | #0 | 8192 × 512 × 1024 | 1.132× | 0.261× | 0 |
| 184 from 372, on-chip search winner | #1 | 6144 × 512 × 2048 | 1.097× | 1.047× | 12 |
| 184 with prequantized deployment control (1184) | #1 | 6144 × 512 × 2048 | 1.098× | 0.302× | 0 |
| 284 from 268 | #0 | 1024 × 256 × 640 | 0.992× | 0.990× | 0 |
| 152 from 268, edits reapplied (1152) | #0 | 16384 × 256 × 640 | 0.990× | 0.990× | 0 |

For 184 the two edits work together within the on-chip family. The 5060 search had retained a prequantized incumbent at deployment. Replaying that incumbent on the 5090 beat the pair by 3.31×. For 284 the proposed prequantized schedule beat the original 5060 on-chip search winner by 3.42× on the 5090, yet its own unedited prequantized parent was faster. Neither ratio is a measured laptop speedup. As with 142, the unchanged donor failed the endpoint check for 152, so we tested its edits on the target schedule separately.

## Where to spend the next tuning budget

1. Compare the best legal backend from each family early, then ablate the winner against both simpler edits and the deployment incumbent. Keep backend gains separate from conditional parameters.
2. Prefer selective extra trials. On 284 same-model and same-board observations the median quick-to-thorough ratio was 1.048×. On 68 thorough-to-extensive comparisons it was 1.001×, with 12 gains and 11 regressions beyond 2%. These searches ran in different processes without interleaving. They cannot establish a causal speedup.
3. Investigate the 39 row-broadcast router affinity gradient mismatches under the existing scalar reference check. Both MLP compile errors rejected persistent waves on a nonpersistent CTA. None of the 41 failed candidates won. Keep the checks intact.

## Reproduction

The local cohort is `autotune_logs/interaction-1223-6h-MM2uJi`. Use its frozen source and the replay harness with Torch 2.15.0+cu132, Triton 3.9.0 and CuTe DSL 4.9.0. The original collection included working-tree changes. The report checks the source digest, physical GPU and software versions against the original environment records.

```bash
B=autotune_logs/interaction-1223-6h-MM2uJi
python -m benchmarks.cohort_evidence "$B" /tmp/six-hour-report.json
# Rebuild the shortlist and optional controls in a new directory.
R=$(mktemp -d)
python -m benchmarks.cohort_recheck "$R" --db "$B/dataset.sqlite" --six-hour-controls
# Example on the original 5090 #1, with the frozen runtime on the import path.
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.cohort_recheck "$R" --board 5090-1 --model 1372
```

The report covers 28 retrieved replays and 319 eligible blocks. It reads completed archives from `analysis/replays/<board>/<case>.json.gz`. The harness refuses to overwrite an existing measurement. The checked-in JSON contains the measured per-seed times and rejected seed IDs, so the aggregate ratios can also be checked without the private archives.
