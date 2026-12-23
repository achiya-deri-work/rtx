# Flat routing search on RTX 5090

On the 10,752-token, 32-expert, top-2 regression, both RTX 5090s selected the same cached Sinkhorn configuration at trial 8. The revised opt-in search improved compiled router forward and backward by **3.52% versus the previous hierarchy** and **1.89% versus the default** on GPU 0. The full FFN benefit is smaller. Keep the public default unchanged.

[Measurements and trial sequences](routing_selection.json) · [Search implementation](../rtx/autotune/_hierarchy.py) · [Fixed-schedule replay](../benchmarks/routing_selection.py)

## What went wrong

The previous hierarchy spent three of its ten opening slots on extra standalone backend representatives. The resulting opening missed the learned composition with cached column reductions. Confirmation picked the better of the measured finalists, but neither contained the useful schedule. The older default measured the composition at trial 9 and could reach a better backward configuration by grouped mutation at trial 12.

The revised [hierarchical search](hierarchical_search.md) keeps the three original deployment controls first. It gives the first eligible cached composition a matched backward comparison using the seed's thread and column grouping. When the forward cache tile is legal, it also tests doubling the forward thread and column counts together and combining both changes. The wider forward geometry keeps rows per lane constant. Optional structural backends remain in reserve. Legality checks, the ten-slot cap, confirmation and the hard-assignment guard still apply. This uses existing kernels and the same precision.

| Trial on GPU 0 | Forward threads / column groups | Backward threads / column groups | Search median |
|---:|---:|---:|---:|
| 5 | 128 / 1 | 256 / 1 | 313 µs |
| 6 | 128 / 1 | 128 / 4 | 309 µs |
| 7 | 256 / 2 | 256 / 1 | 307 µs |
| 8 | 256 / 2 | 128 / 4 | 302 µs |

All four use 16 forward shards and 32 backward shards. The search measures routing from the detached scores, including metadata and the Sinkhorn adjoint. The router-only replays below also include the trainable affinity projection and gradients.

## Controlled results

| Training workload | Baseline | Reference ms | Revised ms | Speedup |
|---|---|---:|---:|---:|
| GPU 0 router | Previous hierarchy | 0.442 | 0.427 | 1.0352× |
| GPU 0 router | Default | 0.424 | 0.416 | 1.0189× |
| GPU 0 full FFN | Previous hierarchy | 0.781 | 0.767 | 1.0184× |
| GPU 0 full FFN | Default | 0.820 | 0.814 | 1.0082× |
| GPU 1 full FFN | Default | 0.747 | 0.741 | 1.0076× |

Each row is a separate paired comparison. Absolute times can differ across captures, including for the same configuration. Speedup is the median of four within-block ratios. A win requires at least 1.015× and every ratio above one. Both router comparisons and the comparison against the previous hierarchy in the full FFN pass that rule. End-to-end comparisons against the default are smaller. Absolute times varied by more than 1.5% in both arms of the previous-router comparison, the GPU 1 fixed FFN and the 96-expert fixed FFN. Their within-block ratios remained consistent.

The two final cold runs used the same seed and independent caches on each board. The default selected the backward-only variant at trial 12 on both devices. The revised search selected the joint variant at trial 8. Full first-hit time, including all FFN components and worker shutdown, was 39.51 → 37.91 seconds on GPU 0 and 39.88 → 36.84 seconds on GPU 1. One cold pair per device cannot establish a compile-time improvement. The GPU 1 cold arms selected different affinity layouts, so the comparison above uses the same loaded layer and changes only the routing token.

## Other workloads

| Tokens | Experts | Top-k | Full FFN versus default | Routing contribution |
|---:|---:|---:|---:|---|
| 7,680 | 96 | 4 | 1.0002× | 1.0003× with experts and affinity fixed |
| 7,680 | 60 | 6 | 0.9901× | Identical routing and affinity, different expert winner |
| 6,144 | 32 | 8 | 1.0016× | Identical routing and affinity, different expert winner |

These three cases used the first revision of the opening. None qualified for the later forward expansion. The first revision improved the top-2 full FFN by 0.8% versus its matched default. A later mutation in that run motivated the explicit forward comparison. These are development workloads. They do not demonstrate a general speedup on unseen distributions, packed routers or laptops.

The first top-8 reference had an unstable second affinity timing. The affinity guard declined to save a lone winner and the benchmark rejected the incomplete replay. A fresh reference cache passed. We retained the original candidate cache.

## Validation and reproduction

The benchmark used Torch 2.15 with CUDA 13.2, CuTe DSL 4.9, synthetic BF16 data, MXFP8 experts, FP32 Sinkhorn and the balanced training preset with paired confirmation. Four input batches check output, input gradients, parameter gradients, fresh execution and hard assignments. Each timing block follows a 320 ms warmup target. The launch order is ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps. The [fixed-schedule harness](../benchmarks/routing_selection.py) reloads the default layer and rebinds only the routing schedule before each capture. The optional `--router-only` path uses a common upstream gradient for the route weights.

Across the six-hour dataset, 489 routing searches reduced to 150 distinct device and workload contexts. All 1,829 proposed opening entries passed CPU legality, uniqueness and serialization checks. Of 84 RTX 5090 contexts, 18 admitted the backward comparison and 13 also admitted both forward variants. The catalog check measures coverage only. The opt-in evidence revision changed, so previously tuned hierarchical policies can require fresh tuning. Default policy identities are unchanged.

Regenerate the [report](routing_selection.json) from the local journals and frozen deployment measurements with the following command.

```bash
R=autotune_logs/route-1223-oj9b
B=autotune_logs/interaction-1223-6h-MM2uJi
python -m benchmarks.routing_study "$R" "$B/dataset.sqlite" /tmp/routing.json
```
