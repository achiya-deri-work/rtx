# Scoring the 25-workload FA4 training goal

One RTX implementation on the RTX 5070 Laptop must qualify each of the original 25 workloads through either path below. A pass requires the selected path to clear its own threshold in at least five of six training blocks. Borderline passes need independent confirmation. Stop tuning and measuring a workload once either path qualifies. Choose the first measurement from the available evidence. Both paths retain the FP32 numerical checks and track forward separately.

- **Speedup:** the smaller of the native Torch FA2 and pinned FA4 latencies divided by the RTX latency must reach 1.20×.
- **Arithmetic capacity:** the public RTX training graph must sustain at least 94% of the device's dense BF16 tensor arithmetic capacity. Once a workload qualifies this way, skip further comparator timing and speedup tuning for that implementation on that device.

The same exception applies to an individual phase or main kernel. A saturated forward leaves the forward comparison queue. For a main-kernel diagnosis, use valid-pair arithmetic and elapsed cycles across all SMs, and confirm a near-threshold result independently. Once confirmed, direct further training work to the remaining phases. The full-training score still includes forward, backward, reductions and conversions. Tensor-pipe active percentage alone cannot establish useful arithmetic capacity. [Confirmed 8K cases and raw counters](fa4_ordinary_training_goal.md#current-release-score)

A previously confirmed main-kernel exemption can carry forward when the frozen input, device, launch geometry and loaded kernel binary all match. For the two 8K D64 backwards, an offline build of source `128541dd37c3ceb1` reproduced the complete cubin extracted from each original hardware-counter capture. This check avoids another profiler run. Public forward and full-training scores use their own timing receipts because other kernels and graph overhead contribute to elapsed time. [Binary verification and supporting measurements](fa4_ordinary_training_goal.md#preceding-8k-causal-register-policy-release)

Count visible query/key pairs separately for each packed sequence, respecting bottom-right causal alignment. For equal head widths `D`, the current algorithm executes two dense products in forward and five in backward, including the score recomputation. Its useful BF16 FLOP count is `4 × D × query_heads × visible_pairs` for forward and `14 × D × query_heads × visible_pairs` for training. Compute utilization by dividing useful FLOPs for all replays in a block by the available FLOPs over the actual SM cycles in that block. The elapsed interval includes prep, reductions, gradient conversion and graph scheduling. Padded products contribute no useful FLOPs. For a kernel that elides a product or computes part of it on FP32 CUDA cores, count only the remaining useful BF16 tensor-core work toward the 94% gate. Such an implementation needs a matching FLOP accounting rule before the capacity scorer can qualify it.

```bash
# Score the current release candidate or list only the unresolved workloads.
python benchmarks/score_fa4_release.py --details
python benchmarks/score_fa4_release.py --list-open

# Revisit the two original speed-only snapshots.
python benchmarks/score_fa4_release.py docs/fa4_release_5070.json \
  docs/fa4_packed16_5070.json --details

# Score a candidate incrementally, including a fresh confirmation in the same report.
python benchmarks/score_fa4_release.py smoke.json packed16.json recheck.json \
  --candidate 8e2c --details --output /tmp/release-score.json

# Make qualification a process exit gate.
python benchmarks/score_fa4_release.py smoke.json packed16.json recheck.json --require-pass
```

With no arguments, the scorer reads the published receipts and selects the Python source digest of the current checkout. Pass explicit report files to inspect other sources, or use `--candidate f5aca32c` to revisit the preceding implementation. Each source retains its own release score.

Replace the example candidate prefix with the one printed for the measured RTX source. Use `--identity PREFIX` to select one implementation and software stack when several share a Python digest. A partial benchmark file can be rescored while it is growing. The JSON includes missing workloads, each attempt, its evidence file, forward/training ratios for every block, and per-arm FP32 errors for O, dQ, dK and dV.

## Measuring arithmetic capacity first

Run the RTX-only probe on the 5070 with `nvcc` available. It captures the public operator, verifies O/dQ/dK/dV against FP32, calibrates dense BF16 warp MMA on the same device, and measures each phase in six warmed replay blocks. It records hardware cycle and global-timer readings at both boundaries on each SM. Each replay block uses its own observed cycles, so changes in laptop boost clock are included. The 5070's independently established dense rate is about 507.8 FLOPs per SM per cycle. A slower calibration cannot lower the release threshold.

```bash
python benchmarks/bench_fa4_capacity.py --rtx-source . \
  --cases b16_4k_bidi_mha128 --output /tmp/capacity-sentinel.json
```

To schedule further comparisons, use `--list-open` with the candidate's complete set of timing and capacity receipts. It omits workloads that already passed through either path. Use `--list-open --phase forward` to exclude independently qualified forward phases from forward tuning.

If a forward phase already qualifies, pass `--phase training` to either `bench_fa4_capacity.py` for an RTX-only measurement or `bench_rtx_fa4.py` for a comparator run. Both measure the complete training call and check O/dQ/dK/dV while skipping the standalone forward benchmark. Use `--phase forward` for an isolated forward confirmation. Both tools default to measuring both phases.

The scorer checks the published shape, length vector and input seed for every workload. It also verifies matched hardware/software across arms, the upstream source pin and digest, native Torch Flash kernel names, finite positive raw times, shuffled orders followed by their reverses, and finite FP32 relative L2 errors at or below 0.025. Runs from the updated benchmark additionally record BF16 input hashes covering Q/K/V/dO and offsets, kernel-source/binary provenance, dispatch settings, and a process invocation ID. Historical evidence uses its recorded Python source, software stack, input seeds and geometry. Keep externally loaded experimental code inside the recorded candidate tree or supply a distinct implementation identity through the raw report's `candidate_config` field.

An FA2 or FA4 input mismatch or numerical failure invalidates the speed comparison. An independent RTX-only capacity result can still qualify the workload. A mismatch between RTX input hashes across attempts, an RTX numerical failure, or a mismatch with the frozen workload geometry invalidates the combined decision.

**Rechecks.** A passing attempt is borderline if any six-block group wins exactly five times or its fifth-best result lies within 1% above its gate (1.212× for speed or 94.94% for capacity). Confirm on the same inputs in a fresh invocation with a different `--order-seed` and a distinct output file. Use six new warmed RTX-only blocks for capacity, or at least three paired orders and their reverses for speed. For capacity, the scorer matches each block's raw clock64 and globaltimer endpoints across all SMs. Reusing even one of the original blocks leaves the result awaiting independent confirmation.

```bash
python benchmarks/bench_rtx_fa4.py --cases packed_gqa128 --pairs 3 --order-seed 127 \
  --rtx-source "$CANDIDATE" --fa4-source "$PINNED_FA4" --output recheck.json
```

Each complete six-block group in a longer attempt must pass. A run with a block count indivisible by six is reported as a screen. Conflicting qualifying attempts remain visible as `conflict`. Include all attempts for the candidate. Copies of an observation cannot confirm a borderline result. Decisions apply to the isolated attention workload and the numerical checks recorded in that run.

## Published starting point

| RTX Python source | Cases measured | Cases passing | Training versus faster baseline |
|---|---:|---:|---|
| `991b74b16956` | 5 | 1 | Packed causal GQA128 [129, 257] reached 1.438× median with 6/6 wins. The other four had 0/6. |
| `0f2ae801ba72` | 20 | 0 | Every initial B16 run had 0/6. The targeted bidirectional MHA128 recheck also had 0/12 at 0.998× median. |

The two published source digests have separate scorecards. The five-case and twenty-case snapshots together cover the frozen workload list. [Five-case raw evidence](fa4_release_5070.json) · [Batch-16 raw evidence and recheck](fa4_packed16_5070.json)

## Timing audit on the 5070 Laptop

The original protocol shuffled all three arms independently before each reverse pair. Each arm had mean position two. The arm drawn in the middle stayed there for both blocks. Across the 16 original B16 cases, **30 of 48 training arm/workload combinations** had unequal counts at positions one, two and three. On the four longer B16 cases the count was **8 of 12**. In the four-case short qualification, FA2 occupied the middle in all six training blocks on both packed GQA workloads. The original reports do not record clocks, power limits, or WDDM scheduling events. Block variation alone cannot identify their cause. [Original B16 blocks](fa4_packed16_5070.json) · [Short qualification](fa4_ordinary_5070/short_training.json)

The original four prewarm replays amounted to roughly **0.05–0.71 ms** on the five small forward cases and **82–305 ms** on the four sustained-long training cases, estimated from each arm's median replay latency. In the 12-block B16 bidirectional MHA128 recheck, the first training block was about 6–8% faster than the median of the subsequent eleven for each arm. Relative speed was more stable than absolute latency. The short dense MHA64 candidate also illustrates why the paired gate matters. Its initial median was 1.219×, with 5/6 blocks at or above 1.20×. In the fresh-order confirmation only 4/6 cleared the gate. RTX ranged from 51.1–51.5 µs in that confirmation while FA4 ranged from 60.5–62.8 µs. The combined result remains a conflict. [Original five-case samples](fa4_release_5070.json) · [B16 recheck](fa4_packed16_5070.json) · [Dense short confirmation](fa4_ordinary_5070/short_dense_confirmation.json)

Future three-arm runs use all six permutations per six-block group. Each arm occupies each position twice and gets exactly one consecutive same-context handoff within the group. Before each phase, four pilot replays per arm estimate its duration. Each measured block starts with replay on its own graph for a common target of at least 10 ms and at least four times the slowest pilot latency. The harness rounds to whole replays (minimum four, maximum 4,096), records the observed prewarm interval, and reuses initialized CUDA events. The requested measured replay count and all six timing samples are retained. These are GPU event intervals over host-enqueued graph replays. They can include submission gaps and competing GPU work.

The scorer keeps the historical reverse-pair checks and applies the full-permutation check to runs marked with the new protocol. It records position counts, latency spans and observed GPU UUIDs. Hardware clocks remain unmanaged. The release score includes every recorded attempt for the selected candidate, including the first run of a failed confirmation.
