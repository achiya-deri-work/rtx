# Gate/up precision study

Use the [matched replay protocol](../README.md) and its private pre-step snapshots. Four per-head Muon trajectories provide three checkpoints apiece. Use the same four batches and two draws per snapshot. Require exact control replays of both the native NVFP4 step and the BF16 SiTU weight-gradient intervention. Both controls are included in each screen. The two screens therefore contain 960 and 768 updates, with 384 repeated controls. The 14 interventions are exploratory and the four seeds remain the units of replication.

## Changes to the gate/up projections

The [CuTe worker](../../../../../../benchmarks/tail_gate_scale.py) subclasses the existing dense 1×16 packer. Leave the physical interleaving, payload, native MMA scale layout and outer factors unchanged. Only the selection of E4M3 scale bytes and corresponding E2M1 values changes. Run in a dedicated process because the experiment temporarily changes the internal packer factory. Each policy gets a separate CuTe compilation key. There is no public dispatch or cache change.

1. Start from BF16 input X divided by its row equalizer or the original BF16 gate/up weight. For each group of 16, compute the original two scale candidates by rounding peak divided by 6 or 4 and by the operand's tensor factor. Use the existing positive-normal E4M3 scale clamp.
2. Test the indicated additional E4M3 codes. Adjacent codes differ by one in the positive E4M3 byte representation, clamped to [8,126]. Requantize to nearest E2M1 for each effective scale and choose the least FP32 summed squared error in the group. Strictly smaller errors win. Ties retain the earlier candidate.
3. Keep the native gate/up product, the BF16 paired preactivation save, the 4/6 SiTU product packing, the down projection and stochastic MS-EDEN backward. The new X and weight bytes are also inputs to backward. This experiment measures the resulting policy as a whole.
4. In the gain study only, multiply the gate epilogue's row equalizer by a constant before forming both preactivations. The pack and the local backward equalizer keep their original values. This is a surrogate derivative. The implementation scales a vector of factors once per layer and includes this work in timing.

| Label | Additional scale codes |
|---|---|
| full | Both neighbors of each original candidate |
| near6, near4 | Both neighbors of only the named candidate |
| selected | Both neighbors of the original winner |
| lower, upper | One neighbor of each original candidate in the specified direction |

Suffixes x, w and xw select activation only, weights only or both. The gain labels base, full and weight use original 4/6, full on both operands or full on weights alone. A numeric suffix adds that many thousandths to 1. For example, full12 applies a 1.012 multiplier. The gain was selected using local measurements on these same checkpoints.

## Operand and learning checks

Evaluate blocks 1, 5, 11 and 16 at each checkpoint with the exact archived next batch, holding layer inputs and incoming derivatives fixed. Each of the 48 observations per policy uses BF16 GEMMs and FP32 SiTU as the reference. Measure relative L2, aligned gain ⟨candidate, reference⟩ / ‖reference‖² and the ratio of norms. Average scalars with equal weight per observation. The dDown diagnostic uses a BF16 product at fixed upstream gradient, isolating the effect of the intervening representations. The actual training run uses NVFP4 for both passes. One-step probe losses use separate data from final evaluation.

The 3,000-step comparison uses the same [optimizer, board, data, initial parameters and validation windows](../../head_muon/protocol.md). Compare mean native validation loss at steps 2,600 through 3,000 to ordinary NVFP4, alongside common BF16 and full MXFP8 controls. Use exploratory paired 95% Student intervals across seeds and preserve the original frozen endpoint limits. These are follow-ups on the original seeds. Some diagnostic jobs shared the training boards. Exclude their wall times from throughput estimates.

## Commands

Follow the [original environment instructions](../../protocol.md). Set `states` to the directory from the [snapshot replay](../README.md). Use fresh output directories when testing a changed implementation. The default programs check existing replay identities and skip completed snapshots.

```bash
export OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m pytest -q tests/test_tail_gate_scale.py
for mod in probe_tail_gate probe_tail_gate_gain measure_tail_gate; do
    CUDA_VISIBLE_DEVICES=0 python -m benchmarks.$mod "$states" --shard 0 &
    a=$!
    CUDA_VISIBLE_DEVICES=1 python -m benchmarks.$mod "$states" --shard 1 &
    b=$!
    wait "$a" && wait "$b" || exit 1
done
python -m benchmarks.probe_tail_gate
python -m benchmarks.probe_tail_gate_gain
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_tail_gate full12 --shard 0 &
a=$!
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.train_tail_gate full12 --shard 1 &
b=$!
wait "$a" && wait "$b" || exit 1
python -m benchmarks.train_tail_gate full12
```

## Layer timing

The [timing worker](../../../../../../benchmarks/profile_tail_gate.py) uses the installed GPU benchmarking skill's paired_bench.py helper. Pass its path with --helper if needed. Use idle devices and a fresh output path. The first command aggregates the raw operand CSVs from both boards.

```bash
python -m benchmarks.report_tail_gate
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.profile_tail_gate 0 --case full12 &
a=$!
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.profile_tail_gate 1 --case full12 &
b=$!
wait "$a" && wait "$b" || exit 1
```

Use the first layer's initialized weights with random BF16 inputs and output gradients. Capture fullgraph forward and backward separately. Check three fresh inputs for exact forward equality with the eager reference using the same peak division instruction. Plain eager uses div.rn and compiled uses div.full. The initial comparison across those modes failed exact equality, so the reference now explicitly selects compiled division. Check finite gradients, advancing stochastic draws and bitwise replay after RNG restoration. Fresh independent NVFP4 draws gave up to 26.1% relative gradient difference. This is a replay check and provides no BF16 gradient error estimate.

For each pair, warm up and run ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four seconds between groups. Average 12 CUDA event measurements per sample. Each arm has 16 samples per pair. Report the reciprocal of the median of four within-group candidate/control median latency ratios. Reverse the pair sequence on GPU 1. The JSON records all timings and the median, p95 and p99 of the sample means.
