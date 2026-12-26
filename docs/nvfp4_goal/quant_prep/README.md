# Autotuning fresh NVFP4 forward preparation

The current BF16 weights and inputs are scanned and packed inside every forward. The search keeps the 16×16 square weight fit, 4/6 selection, row equalization, both weight layouts and MS-EDEN backward. [Optimizer-prepared weights](../pair_peak/recheck/README.md) are a separate training path.

The [follow-up search](gate/README.md) adds concurrent down packing and gate/up execution. It includes a single-grid GEMM experiment and measurements of the actual winners from revision 35.

## What a normal 16-trial search selected in revision 34

Both HOME RTX 5090s picked the same plans. These are isolated routed experts with supplied assignments. Both directions include their own input preparation. Routing, shared experts and optimizer are excluded. Ratios divide control time by candidate time. The last column uses a full six-product MXFP8 control.

| H128, tokens | GPU | Selected | F vs prior | B vs prior | F+B vs prior | Weakest F+B group | F / B / F+B vs MXFP8 |
|---|---:|---|---:|---:|---:|---:|---|
| E32 D512 k4, 4,096 | 0 | joint_stream | 1.029× | 1.018× | 1.023× | 1.021× | 1.205 / 1.049 / 1.105× |
| E32 D512 k4, 4,096 | 1 | joint_stream | 1.012× | 1.022× | 1.019× | 1.015× | 1.159 / 1.056 / 1.095× |
| E128 D768 k4, 8,192 | 0 | gate_stream | 1.017× | 0.997× | 1.005× | 0.993× | 1.123 / 1.997 / 1.615× |
| E128 D768 k4, 8,192 | 1 | gate_stream | 1.030× | 1.001× | 1.014× | 0.992× | 1.167 / 2.057 / 1.672× |

The E32 control is compact_cta. All eight combined groups improved. The E128 control packs down first and scatters separately. The winner packs gate/up first and fuses scatter with the down pack. All eight forward groups improved. Some combined groups lost. No new forward pass reached 1.35× MXFP8 here.

[Normal search 0](full-search0.json) · [Normal search 1](full-search1.json) · [Reload 0](full-reload0.json) · [Reload 1](full-reload1.json) · [Separate E32 confirmation 0](full-paired0.json) · [All other pairs 0](paired0.json) · [All other pairs 1](paired1.json)

## How to search

The [training tuner](../../../rtx/autotune/situ_experts.py) retains the first eight seeds and tries the new schedules in the next eight. It ranks by forward plus backward. Use a balanced or higher budget on the experimental NVFP4 SiTU MoE with dynamic square weights, H128, RHT16, hidden route gradients and full balanced scatter. A time budget may expire before the trial cap. Existing numerical policies remain explicit.

For a targeted pass, supply a previously measured grouped-scatter schedule as `preparation_base` to `tune_situ_experts` with the same shape and policy. The restricted search fixes the GEMMs, gradient tiles and panel widths, including the previous schedule as a control. This scope has its own cache context. The broader tuner also crosses preparation with other gate implementations. This archive uses kernel revision 34. Running the commands below now also considers concurrent packing in revision 35.

* [Joint preparation](../../../rtx/kernels/situ_joint_banks.py) scans X and both weight banks on one grid. The joint variants publish the three factors before a grid of independent scatter and weight tiles. The local variants reduce just the relevant operand's partials inside each packing CTA. This cuts preparation to two launches. The extra reads grow with operand size.
* The _stream variants give consumed BF16 weights lower L2 retention priority. The _cta variants keep ordinary loads. Both orientations are produced from one 4/6 choice. Existing schedules can overlap the second scan with the first pack or prepare the operands separately.
* The [cooperative probe](../../../benchmarks/probe_situ_cooperative_banks.py) uses a single resident kernel, a private counter memset and a grid rendezvous. The best of three cooperative variants lost to the fastest multi-launch alternative on every shape both warm and after a 256 MiB sweep on GPU 0. E32 4K took 22.53 vs 16.38 µs warm and E128 8K took 138.13 vs 90.22 µs. It stays benchmark-only. [Raw samples](coop0.json)

## Five focused searches per GPU

[GPU 0](search0.json) and [GPU 1](search1.json) recorded 94 successful trials. Fresh processes reused the winners without appending observations. With no change in winner the paired driver deliberately measured the best new joint or local challenger and wrote `selected=false`. These losses are excluded from the winner table above.

| Workload | GPU 0 / GPU 1 decision | Compiled F+B ratio for the measured candidate |
|---|---|---|
| E32 4K | local_stream / joint_stream | 1.019 / 1.019× |
| E32 8K | Retain gate_cta on both | Forced joint_cta 0.984 / 0.982× |
| E36 D768 k6 7,680 | Retain gate_cta on both | Forced joint_cta 0.991 / 0.998× |
| E64 D1024 k8 4K | Retain gate_stream / select gate_cta | Forced joint_stream 0.970× / selected gate_cta 0.989× |
| E128 8K | gate_stream on both | 1.005 / 1.014× |

On E64 GPU 1 an eager graph advantage of 0.8% reversed under compilation. Keep the existing E64 recommendation. The search does not guarantee improvement at small margins. For E32 GPU 0 only, the broader search selected a different plan and required an additional compiled comparison. For the other three rows in the first table the full plan matched a measured focused winner exactly.

## Reproduce

Torch 2.15.0+cu132 and CuTe DSL 4.9. Cold focused searches took 12.9–15.7 seconds per shape. Normal 16-trial searches took 19.0–19.9 seconds. The four normal reloads took 3.8–7.1 ms. Compiled fullgraph comparisons used separate forward and backward CUDA Graphs with matched inputs, weights and assignments. The benchmark checks the FP32 reference and byte equality of outputs, gradients and RNG progression between preparation schedules on changed draws, zero rows, reassigned routes and changed weights.

Each group runs four observations per arm, each averaging 16 consecutive forward and backward replays. Group order is ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps. GPU 1 reverses the arm labels. Speedups use the reciprocal median of candidate/control group median time ratios. Test a new normal winner separately whenever it differs from the focused run.

```bash
out=$(mktemp -d)
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
for i in 0 1; do
  export CUDA_VISIBLE_DEVICES=$i
  ids=(6 3 5 1 0)
  full=(5 3)
  flags=()
  if (( i )); then ids=(3 6 1 0 5); full=(3 5); flags=(--reverse); fi
  python -P -m benchmarks.tune_situ_quant_prep "$out/search$i" "${ids[@]}"
  python -P -m benchmarks.compare_situ_quant_prep "$out/search$i" 5 3 6 0 1 "${flags[@]}"
  python -P -m benchmarks.tune_situ_quant_prep "$out/full$i" "${full[@]}" --full
  python -P -m benchmarks.tune_situ_quant_prep "$out/full$i" "${full[@]}" --full --reload
done
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.compare_situ_quant_prep "$out/full0" 5 --full
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.probe_situ_cooperative_banks "$out/coop0.json"
python -P -m pytest -q tests/test_situ_joint_banks.py
```
