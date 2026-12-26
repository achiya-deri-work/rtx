# Fixed-pool comparison protocol

The [phase profiles](../README.md) describe the two encoder stacks. Use the [masked training environment](../../masked_e32/protocol.md) with HOME 5090s, Torch 2.15.0+cu132, CuTe DSL 4.9 and the original TinyStories shard. All results here use seed 741. GPU 0 runs AdamW and GPU 1 runs Muon plus AdamW. Optimizer effects and device differences cannot be separated across boards. Compare routing policies within each row.

## Schedules

Every model computes five FP32 Sinkhorn iterations independently per 512-token sequence. Conditional repair has a limit of 64 rounds. The new hard decision builds a top-four matrix with IDs offset by the pool's expert base. The resulting quota histograms and thresholds are indexed by both pool and expert. One CUDA conditional loop advances all pools concurrently. The local expert ID goes to the existing differentiable gate and full-size expert gather. Assignment is detached and the selected log weights come from the unmodified transport. The experiment changes no initialization, normalization or optimizer settings.

- E128 has four D768 layers, 64 sequences and 128 experts. The global control uses the faster warp maxima selector on all 32,768 rows and the bounded tie hash. The plain candidate uses four pools of 8,192 rows. Both do five quantile price updates. The fast candidate uses three updates and 2,048 priority keys per segment, with a fallback area for overflow. A fixed token/expert hash adds up to 0.05 to repair destination scores. This deliberately changes scores beyond tie breaking.
- E32 has six D512 layers, 16 sequences and 32 experts. The control retains the existing [concurrent E32 schedule](../../masked_e32/stack/concurrent/protocol.md), including the specialized count and shared-expert overlap. The candidate balances four groups of 2,048 rows, using three price updates, 2,048 keys and a repair offset up to 0.10. Both finish with the same histogram checks. The candidate additionally checks the per-pool quotas. E32's standalone speed comparison uses the new global selector. The model comparison uses the existing E32 global selector.
- Both candidate schedules check that every pool gives every expert exactly 256 assignments. The model also checks 1,024 assignments per expert globally. With 512-token examples the boundaries never split a sequence. The specialized kernels require these fixed shapes.

## Measurements

The replay inputs are detached FP32 probabilities captured after optimizer updates 44, 268 and 524 from the original models. For each selected pool count, replay checks unique in-range expert IDs and exact local and global totals. With the bounded tie hash, all global and the first and last plain pooled snapshots are also checked against the independent Torch solve. The means for selected mass and assignment changes cover the full snapshot set. Changes are the fraction of token-expert pairs outside the reference top four. A permutation has zero cost.

Each replay window times eight graphs of 18 E32 calls or three graphs of 12 E128 calls with CUDA events. Initialization-only timing uses the last snapshot. The screens use four interleaved groups separated by four seconds. Projecting the order onto two arms gives ABBABAAB, BAABABBA, BAABABBA and ABBABAAB on GPU 0. GPU 1 reverses creation and measurement. Speed is the reciprocal of the median ratio of candidate to control group medians. The displayed p50 values pool all windows per arm. Their ratio can differ slightly from the paired speed.

The model measurements include the optimizer, gradient clipping and metric transfer. Each precision runs in its own process with two resident graphs. Setup, compilation, validation and intergroup gaps are excluded. Peak allocated memory depends on construction order. Compare arms within format only. The original screens have 12 warmup updates followed by 16 windows of 32 updates. The longer comparisons repeat that prefix and advance the live models to 1,000, then use four groups of four windows of 125 updates per arm through 3,000. The late timings cover steps 1,001 through 3,000.

Validation uses all 77 masked byte targets per sequence. Error is one minus masked accuracy. The regular window is the last 16 batches of the corpus, with masking seed 19873. A second window at step 3,000 uses the preceding 128 batches and masking seed 19874. Training starts at byte zero and uses mask seed 8741. Windows are disjoint within each run. The wide window has eight times as many predictions, with correlation within sequences. These are single-seed screens. Different expert counts also have different token budgets.

## Reproduction

Use fresh filenames. Set `i` to the physical board number and `b` to a shared output directory. The corpus, GPU UUIDs and archived model schedules are checked by the harness.

```bash
export CUDA_VISIBLE_DEVICES="$i" PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3 MAX_JOBS=2
export CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PATH
mkdir -p "$b"/{small,training,tuning,learning}
e=32
rev=()
if (( i )); then e=128; rev=(--reverse); fi
python -P -m benchmarks.sample_pool_scores "$e" "$i" "$b/poolin$i.pt"
python -P -m benchmarks.probe_repair_max "$b/warpm2$i.json" "${rev[@]}"
```

Once both sets of tensors exist, run the following on each board. The older unbounded replays in the report omit the stable option. They are retained for the tie investigation. The tie audit targets the archived Torch version.

```bash
python -P -m benchmarks.probe_parallel_qb "$b/poolin$i.pt" "$b/pfix$i.json" --stable "${rev[@]}"
python -P -m benchmarks.probe_parallel_qb "$b/poolin$((1-i)).pt" "$b/pswap$i.json" --stable "${rev[@]}"
if (( i == 0 )); then
    python -P -m benchmarks.audit_qb_tie "$b/poolin1.pt" "$b/audittie.json"
fi
screen() {
    python -P -m benchmarks.screen_parallel_qb "$b/poolin$1.pt" "$b/tuning/$2$i.json" "${rev[@]}" "${@:3}"
}
screen 1 qbtune
screen 1 qbd --disperse
screen 1 qbl --late
screen 0 qlsmall --late
screen 0 qssmall --small
python -P -m benchmarks.train_parallel_qb "$i" "$b/training/pnv$i.json" nv
for fmt in nv mx; do
    python -P -m benchmarks.train_parallel_qb "$i" "$b/training/speed$fmt$i.json" "$fmt" --variant short_bins
    python -P -m benchmarks.train_e32_pools "$i" "$b/small/sp32$fmt$i.json" "$fmt"
    python -P -m benchmarks.train_parallel_qb "$i" "$b/learning/learn128$fmt$i.json" "$fmt" --variant short_bins --long-run
    python -P -m benchmarks.train_e32_pools "$i" "$b/learning/learn32$fmt$i.json" "$fmt" --long-run
done
```

Rebuild all tables once both boards finish. The JSON files under this directory also suffice to regenerate tables without training data or GPU access.

```bash
python -P -m benchmarks.report_parallel_qb "$b"
python -P -m benchmarks.report_pool_updates "$b/training"
python -P -m benchmarks.report_pool_learning "$b"
python -P -m pytest -q tests/test_parallel_qb.py tests/test_sparse_stack_kernels.py tests/test_routing_fused_prices.py tests/test_e32_quota_bins.py tests/test_sparse_sequence_routing.py
```
