# H128 SiTU training by weight preparation

**E64 at 4,096 tokens and E128 at 8,192 tokens passed both 1.35× targets with optimizer-prepared weights.** The December 25 scan experiment starts each forward with BF16 weights. It measures a different path. These results cover isolated routed experts on two HOME RTX 5090s with supplied assignments. Each speedup divides the time of a full six-product MXFP8 control by NVFP4 time in the same study.

[Deferred transpose check](deferred/README.md) · [Scores including weakest groups](scores.csv) · [Historical dynamic coverage](../overview.md) · [Prepared schedule selection](../directional/writeback/selection/README.md)

## Prepared training

[Current-tree recheck on both 5090s](recheck/README.md) confirmed the earlier E64 and E128 passes in every group. Prepared forward reached 1.943–1.971× and 2.092–2.112× respectively. The table below retains the original measurements.

The previous update produces both packed weight layouts using directional 1×16 fits and delayed outer factors. Forward packs the new inputs. Backward prepares the batch-dependent operands. The update column includes the optimizer and publication of the next weights. It excludes routing decisions, the shared expert and the rest of the model. The ranges span the two cards. Passes require **every group** to clear both phase targets.

| Experts, width, routes | Tokens | Weight producer | Forward | Backward | Update | Both phases |
|---|---:|---|---:|---:|---:|---|
| E32 D512 k4 | 4,096 | [AdamW](../directional/writeback/transfer/finish/backward/gate/floor/README.md) | 1.434–1.449× | 1.160–1.182× | 1.108–1.114× | Backward short by 9–10 µs |
| E32 D512 k4 | 8,192 | [AdamW](../directional/writeback/transfer/finish/backward/gate/floor/README.md) | 1.440–1.452× | 1.408–1.434× | 1.222–1.230× | Pass |
| E64 D1024 k8 | 4,096 | [AdamW](../directional/writeback/transfer/finish/README.md) | 1.965–1.979× | 1.870–1.896× | 1.331–1.332× | Pass |
| E128 D768 k4 | 8,192 | [Muon](../directional/writeback/muon/README.md) | 2.093–2.107× | 2.104–2.143× | 1.250–1.257× | Pass |

These are the earlier paired results. In those runs, changing from fresh directional packing to prepared weights reduced forward from 143–144 to 95–97 µs on [E64](../directional/writeback/transfer/finish/timing.csv) and from 161–166 to 91–93 µs on [E128](../directional/writeback/muon/timing.csv). The comparison includes changes in scale timing and scheduling. It gives the size of the difference within the same study. No prepared layer was retimed in the scan experiment.

## Fresh square packing on December 25

Both NVFP4 arms scan the current BF16 banks, fit 16×16 scales with 4/6 selection and produce both orientations during forward. The candidate reduces pairs of BF16 magnitudes using the native packed maximum instruction. The scalar control uses the previous integer magnitude reduction. Each NVFP4 arm uses the same compiled seed rewrite. The MXFP8 arm pays for its own packing. No optimizer runs here.

| Experts and tokens | Candidate F / MX | Candidate B / MX | Weakest F / MX | Candidate F / scalar NV | Candidate F+B / scalar NV |
|---|---:|---:|---:|---:|---:|
| E64 4,096 | 1.257–1.261× | 1.886–1.925× | 1.227× | 0.989–0.999× | 1.000–1.000× |
| E128 8,192 | 1.110–1.118× | 2.009–2.045× | 1.090× | 0.998–1.015× | 1.001–1.007× |
| E36 7,680 | 1.377–1.391× | 1.723–1.783× | 1.371× | 1.003–1.008× | 1.005–1.008× |

Keep the current schedules. E64 preparation improved by about 5% with warm data, then tied after a 256 MiB sweep. E128 had mixed results. E36 gained less than 1% across the full layer. In a second screen we combined all scans, reduced three factors and packed the two banks alongside input scatter. We forced joint scatter in both preparation arms, including E128. This cost 14–22 µs after the sweep on the larger shapes. E36 looked faster in isolation. With 2,048 coefficients per warp and eight warps per scan block, E36 forward throughput fell 2.4–3.4% over the full graph.

## Validation and reproduction

* The [preparation screen](../../../benchmarks/probe_situ_pair_peak.py) compares all returned bytes after filling the outputs with different sentinels. It covers zero and Gaussian inputs with standard deviations 1e-23, 1 and 0.02. Each timing mode retains 24 samples per variant. [Packed scan 0](peak0.json) · [Packed scan 1](peak1.json) · [Combined 0](mix0.json) · [Combined 1](mix1.json)
* The [compiled layer comparison](../../../benchmarks/compare_situ_pair_peak.py) checks activations, all four gradients and RNG state byte for byte between NVFP4 arms. It changes weights and assignments and tests zero rows. The FP32 check bounds cosine and relative error on synthetic inputs. These tests do not establish convergence. [Packed 0](pch0.json) · [Packed 1](pch1.json) · [Combined 0](mixfull0.json) · [Combined 1](mixfull1.json)
* Torch 2.15.0+cu132, CuTe DSL 4.9. Each layer observation averages 16 CUDA Graph replays. Four groups follow ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps. GPU 1 reverses build and measurement order. The fresh experiment reports the reciprocal median of the four NVFP4/control time ratios. Archived prepared results retain their original aggregation. Each group uses its own control.
* The [report](../../../benchmarks/report_situ_pair_peak.py) reads the existing prepared studies and both fresh comparisons. Every result carries its source and weight preparation. Run these commands in the project environment from the repository root. Use an empty output directory for new measurements.

```bash
out=$(mktemp -d)
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
for i in 0 1; do
  export CUDA_VISIBLE_DEVICES=$i
  flags=()
  if (( i == 1 )); then flags=(--reverse); fi
  python -m benchmarks.probe_situ_pair_peak "$out/peak$i.json" "${flags[@]}"
  python -m benchmarks.probe_situ_pair_peak "$out/mix$i.json" --combined "${flags[@]}"
  python -m benchmarks.compare_situ_pair_peak "$out/pch$i.json" 6 3 1 "${flags[@]}"
  python -m benchmarks.compare_situ_pair_peak "$out/mixfull$i.json" 1 --variant base_2048_8 "${flags[@]}"
done
python -m benchmarks.report_situ_pair_peak | diff - docs/nvfp4_goal/pair_peak/scores.csv
python -m pytest -q tests/test_situ_pair_peak.py
```
