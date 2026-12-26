# Reproducing the D512 backward study

Use the two RTX 5090 devices and environment from the [original training protocol](../protocol.md). Keep the same inputs, masks, evaluation targets, clipping, initialization, optimizer parameters, graph capture, rounding stream and projection tiles. The MXFP8 model uses its original schedule throughout. The two NVFP4 models with mixed backward change only how the O projection produces dX and dW. The first 12 updates are standard NVFP4. Both intervention arms share the 148 mixed steps that follow. One keeps using mixed backward after update 160. The other switches back to standard NVFP4 at update 161.

## Operand layouts

Each lane reads 16 BF16 features from one row. Each 32×128 tile exchanges values through FP32 shared memory, with a CTA barrier before the transposed read. Each pair of lanes then owns a column of 32 tokens. Each lane emits one 16-token NVFP4 group with its corrected scale. The second pass uses the same Philox key with a logical offset of 256 + 8192 × 512 / 16. This skips the original dX scale draws and leaves dW rounding unchanged. The peak reduction still uses the two-entry ABI. The unused reduction returns zero. The column packer emits neither a row NVFP4 tensor nor a transposed NVFP4 weight.

The shared-read candidate also packs MXFP8 before the transposed read. Two neighboring lanes own one scale for 32 features. The row MMA128 scale address for row r and column c is

```text
512 × (4 × floor(r / 128) + floor(c / 128))
+ 16 × (r mod 32) + 4 × (floor(r / 32) mod 4) + (floor(c / 32) mod 4)
```

It reads the lane registers without modifying the values already published to shared memory. A separate 64-CTA kernel packs the transposed 512×512 weight. The independent vector candidate packs that weight and the 8192×512 row operand in a single launch while the NVFP4 column kernel reads dY independently. Both use the original MXFP8 GEMM.

## Measurements

Each isolated timing sample averages 384 CUDA graph replays of the same backward inputs. Four samples per candidate per group, four groups with rotated and mirrored order and four seconds between groups. This is a warm-cache screen. It includes both products and operand preparation, with a fixed seed. Changing inputs and seeds is checked outside timing. The full-update study uses actual training data and a fresh forward and backward. Use the group minimum over both wall and CUDA clocks for the 1.25× requirement. Total times retain host stalls. Graph construction, validation, handoff and the first 12 steps are outside the measured windows.

Run the following from the repository root in the same environment with the project extension cache available. Schedule each command on an idle board.

```bash
set -e
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
out=$(mktemp -d)
export CUDA_VISIBLE_DEVICES=1
python -P -m benchmarks.bench_output_dw_pack "$out/modes.json"
python -P -m benchmarks.bench_output_dw_pack "$out/shared.json" --shared
python -P -m benchmarks.train_output_columns muon "$out"
python -P -m benchmarks.tune_output_columns "$out/search.json"
python -P -m benchmarks.replay_output_columns muon "$out/recheck"
export CUDA_VISIBLE_DEVICES=0
python -P -m benchmarks.train_output_columns adamw "$out"
python -P -m benchmarks.confirm_output_columns adamw "$out/confirm"
python -P -m benchmarks.report_output_columns "$out"
python -P -m benchmarks.report_output_followup "$out"
python -P -m pytest -q tests/test_output_columns.py tests/test_early_gradient_window.py tests/test_situ_transfer.py
```

## Timing the intervention and checking transfer

The isolated search compares 33 valid MXFP8 configurations in three stream schedules. Each must reproduce both output tensors byte for byte on two batches. It discards one warmup round, then measures five shuffled rounds of 128 graph replays per sample. This screen selected q1g0, q2g3 and q4g8 in dX-first order. The replay script locks these identifiers for reproducibility. The archived report verifies the original ranking. A fresh screen can change that ranking.

Each Muon replay starts from a saved state after 12 matched updates. Each of the four groups advances every arm from update 13 through 160 in four windows of 37 updates. Groups are separated by a full restore and a four-second gap. The replay restores the optimizer state after update 12. It checks matching RNG positions between NVFP4 arms and compares loss, accuracy and pre-clip norms to the archived trajectories. This timing experiment repeatedly measures the intervention. Its groups do not represent additional seeds or additional training data.

AdamW confirmation uses three new initializations and masking seeds. Training uses the original 12,288,000 source positions with different masked targets. The same final validation inputs and targets are used across all arms and seeds. They occupy 256 batches starting one quarter of the way through the shard, disjoint from training, the earlier midpoint evaluation and development windows. Each arm has its own training history. The intervention shares its first 12 updates with the NVFP4 control, runs the mixed graph until update 160, then transfers the state to a standard NVFP4 graph. The confirmation counts this transfer in a separate wall metric. It times one explicit Python garbage collection before the first group. This cost and setup are recorded outside training. This does not establish the cause of previous stalls.

## Sources

- [CuTe column pack and streams](../../../../../../../benchmarks/output_dw_pack.py) and [shared-read alternatives](../../../../../../../benchmarks/output_shared_read.py)
- [Isolated comparison](../../../../../../../benchmarks/bench_output_dw_pack.py) and [isolated search](../../../../../../../benchmarks/tune_output_columns.py)
- [Inductor pass and matched training](../../../../../../../benchmarks/train_output_columns.py), [Muon replay](../../../../../../../benchmarks/replay_output_columns.py) and [fresh AdamW training](../../../../../../../benchmarks/confirm_output_columns.py)
- [Initial audit](../../../../../../../benchmarks/report_output_columns.py), [follow-up audit](../../../../../../../benchmarks/report_output_followup.py) and [tests](../../../../../../../tests/test_output_columns.py)

The memory check uses the same GPU tests as direct execution.

```bash
compute-sanitizer --tool memcheck --report-api-errors no --error-exitcode 42 python -P -m pytest -q tests/test_output_columns.py -k 'pack or shared_bits or changed_inputs'
```

The archived confirmation hashes record the script used for training. After the run, the script gained an empty initialization for the local counts dictionary before its fixed-order loop to satisfy static analysis. The s16 arm assigns the actual counts before the prefix arm consumes them.
