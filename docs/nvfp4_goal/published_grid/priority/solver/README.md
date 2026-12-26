# E128 cache policies with CuTe Muon

[Reusing rounding seeds](partners/README.md) with ordinary stores subsequently improved full expert updates by 0.32–0.37% at 8K on both cards. Forward remains below target.

[Group ratios and percentiles](timing.csv) · [Benchmark](../../../../../benchmarks/compare_situ_pack_policy.py) · [Solver parity](../../../../../tests/test_situ_pack_policy.py)

Keep ordinary stores. All four policies cleared both 1.35× phase targets against full MXFP8 in all four groups. Against ordinary NVFP4 they **lost 0.58–1.51% in complete update throughput** and lost every update group. This is one routed layer with immediate reuse at 8,192 tokens, D768, top four, 128 H128 experts and 256 slots per expert. It does not include the rest of the decoder or validation. No change to the training scorecard.

| HOME GPU and policy | Forward / MX | Backward / MX | Update / MX | F+B / NV | Optimizer / NV | Update / NV |
|---|---:|---:|---:|---:|---:|---:|
| [0 split](cut0.json) | 1.370× | 2.076× | 1.176× | 1.035× | 0.980× | 0.993× |
| [1 now](cut1.json) | 1.375× | 2.030× | 1.169× | 1.008× | 0.978× | 0.985× |
| [0 dx_drop](drop0.json) | 1.366× | 1.945× | 1.174× | 1.003× | 0.990× | 0.993× |
| [1 dx_release](drop1.json) | 1.370× | 1.985× | 1.178× | 1.004× | 0.991× | 0.994× |

Split raises L2 priority for gate/up weights saved for dX and the down forward weights and scales. Now prioritizes both forward banks and deprioritizes their backward copies. Both dx variants restore normal priority on the gate/up dX payload after its GEMM. The release variant otherwise follows split. The drop variant also leaves forward down scales at normal priority. The added release launch counts in backward. No hardware cache hit rate is inferred from these timings.

Both controls and the candidate use five CuTe Muon iterations. The benchmark checks the outputs and gradients against FP32 and compares each candidate with ordinary NVFP4 over three changing steps with matched RNG and fresh scale summaries. The separate solver test compares parameters, FP32 state and optional summaries with the Torch implementation. For each control, four interleaved groups include four six-update samples per arm per group. Ratios are the reciprocal of the median candidate/control time ratio across groups. These are selected warm trials, with one GPU per policy. See the [earlier comparison](../README.md) for different optimizer and reuse conditions.

## Reproduction

Use the [same environment](../README.md) and run sequentially from the repository root with fresh output paths.

```sh
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
for i in 0 1; do
  export CUDA_VISIBLE_DEVICES=$i
  if [ "$i" = 0 ]; then a=split; b=dx_drop; rev=""; else a=now; b=dx_release; rev=--reverse; fi
  python -m benchmarks.compare_situ_pack_policy "$out/cut$i.json" cute now payload split forward value relax --pair "$a" $rev
  python -m benchmarks.compare_situ_pack_policy "$out/drop$i.json" cute release dx_release dx_only dx_drop dx_relax down_release --pair "$b" $rev
done
python -m benchmarks.report_situ_bank_priority "$out"
```
