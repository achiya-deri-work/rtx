# D512 stochastic rounding and split-K at 8K

The combination won all 16 paired groups against [zero-aware gradient packing](../zero_guard/README.md). Muon still needs **73–80 µs per update** to reach 1.25× matched MXFP8, using median wall times. Keep this as a benchmark experiment. The gain is small and both changes affect the training trajectory.

| Full update / MXFP8 | Control | Four Philox words | Split-K | Both | Both vs control |
|---|---:|---:|---:|---:|---:|
| [AdamW](packets0.json) | 1.32164× | 1.32494× | 1.32421× | 1.32838× | +0.495% |
| [AdamW reversed](pktconfirm0.json) | 1.32059× | 1.32301× | 1.32470× | 1.32624× | +0.418% |
| [Muon](packets1.json) | 1.23182× | 1.23193× | 1.23095× | 1.23480× | +0.233% |
| [Muon reversed](pktconfirm1.json) | 1.23053× | 1.23490× | 1.23464× | 1.23630× | +0.466% |

[All timing windows summarized by arm](updates.csv) include phase medians, peak allocation, validation and wall time percentiles over 16 windows of 32 updates. Each order uses four paired groups separated by four seconds after 12 warmup updates. Each optimizer ran on its own RTX 5090. All arms used seed 741, six bidirectional blocks, QK RMSNorm and 16 × 512 masked-byte inputs. The results measure a single seed twice.

The packet variant draws four scale samples from one Philox counter instead of using the first word of four counters. It reserves the same counter range and leaves sign generation alone. The split variant divides SiTU down dW into four partial results and changes the FP32 reduction order. Both together reduced median backward time from 3.017–3.018 to 2.984–2.989 ms on Muon.

The two controls reproduced their archived 524 training readings and five validation checks. Each variant reproduced its own readings in reverse order. CUDA generator states agreed across NVFP4 variants at the checkpoints. The combined variant increased final validation loss by 0.00070 under AdamW and 0.00161 under Muon compared with the NVFP4 control. This short run cannot establish convergence. The packet replay test compares packed bytes against an independent integer Philox implementation for projection, down and gate/up.

## Reproduce

Use the same environment and GPU assignments as the zero-aware study. Run these commands from the repository root. The report checks the saved results against the adjacent zero_guard directory.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
root=$(mktemp -d)
b="$root/packets"
mkdir "$b"
for i in 0 1; do
  (
    export CUDA_VISIBLE_DEVICES=$i
    opt=adamw
    if [ "$i" = 1 ]; then opt=muon; fi
    python -P -m benchmarks.compare_dense_packets "$opt" "$b/packets$i.json" packet split combined
    python -P -m benchmarks.compare_dense_packets "$opt" "$b/pktconfirm$i.json" packet split combined --reverse
  ) &
done
wait
ln -s "$PWD/docs/nvfp4_goal/masked_dense/refresh/zero_guard" "$root/zero_guard"
python -P -m benchmarks.report_dense_packets "$b"
python -P -m pytest -q tests/test_dense_packet_rounding.py tests/test_ms_eden_rng_reference.py
```
