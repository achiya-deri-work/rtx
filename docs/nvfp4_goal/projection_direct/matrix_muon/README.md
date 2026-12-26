# Grouped Muon on the larger training matrix

[Full update measurements](summary.csv) · [Runner](../../../../benchmarks/profile_matrix_muon.py) · [Audit](../../../../benchmarks/report_matrix_muon.py)

These exploratory tests compare grouping the 2D hidden projections against stock Muon on the [five-model study](../../matrix/README.md) recipe. Both paths keep routed expert banks on their existing independent batched updates. Each model uses one precision for QKV, O and SiTU throughout. The rest of the optimizer and attention are unchanged. Deterministic CUDA Graph replay, CUBLAS_WORKSPACE_CONFIG=:4096:8, Torch 2.15.0+cu132.

| Model | Precision | Full step speedup | Groups won | Stock minus grouped optimizer time |
|---|---|---:|---:|---:|
| [Dense 32M](dense32-fixed-0.json) | NVFP4 | 1.067× | 4/4 | 0.974 ms |
| [Dense 32M](dense32-mx-0.json) | MXFP8 | 1.061× | 4/4 | 1.000 ms |
| [MoE 82M, H128](moe82-fixed-1.json) | NVFP4 | 1.036× | 4/4 | 0.748 ms |
| [Dense 97M](dense1024-fixed-0.json) | NVFP4 | 0.984× | 0/4 | −0.611 ms |
| [Dense 97M](dense1024-mx-0.json) | MXFP8 | 0.983× | 0/4 | −0.607 ms |

The dense rows ran on HOME 0 with seed 711. MoE ran on HOME 1 with seed 712 and reversed arm order. Each record covers two 600-update trajectories, with exact comparisons of parameters, masters, momenta including expert banks, Adam states and CUDA RNG at the listed steps. Both final readouts agreed. Each timing observation averages eight full updates. The four groups follow ABBABAAB, BAABABBA, BAABABBA, ABBABAAB separated by four seconds. Speedup is the reciprocal median grouped-to-stock group latency ratio. The phase breakdown uses separate event measurements. Setup includes the first ten updates and compiler caches can be shared between arms. Memory records are incremental allocations during setup with both arms in one process.

**Do not extend grouping blindly.** NVFP4 MoE 307M failed the first parity check on HOME 1 at step 10. Tensor zero differed by up to 0.00156402587890625. The cause has not been isolated. No timing was accepted. Keep stock on that model and on D1024. The bounded grouping prototype has CPU checks only. No public or model defaults changed.

Reproduce with an idle GPU using the filename, architecture and precision code (`fixed` or `mx`) as the arguments to `python -m benchmarks.profile_matrix_muon`. Use `--reverse` for HOME 1. The output file must be new. Run `python -m benchmarks.report_matrix_muon docs/nvfp4_goal/projection_direct/matrix_muon` to check the archived successful trials.
