# Do the D512 SiTU changes generalize to new seeds?

[Follow-up on the early gradient slowdown](window/README.md)

**Keep the standard NVFP4 backward.** The best settings from the [rotation and rounding search](../README.md) raised mean loss for both optimizers on seeds 751–753. Each setting improved one of three pairs. The same was true of a separate [12-update MXFP8 start](../../precision_tail/README.md). The standard NVFP4 schedule passed all 24 timed groups at 1.25× MXFP8. Its loss was higher on all six pairs at the same number of tokens.

[Per seed](seeds.csv) · [Means and paired differences](summary.csv) · [Timing groups](groups.csv) · [Validation curves](curves.csv) · [Training loss in 50-update windows](training.csv) · [MXFP8 start](early.csv)

## Fixed data and full update speed

The table gives means across three seeds on 315,392 masked targets in the middle of the shard. Native evaluation uses the training forward format at step 1,500. Common evaluation copies the same trained weights into the MXFP8 graph and then restores the reference weights. Cross-entropy is in nats per masked byte.

| Optimizer | Training precision | Native loss | Accuracy | Common loss | Speed vs MXFP8 | Lowest wall group |
|---|---|---:|---:|---:|---:|---:|
| AdamW | MXFP8 | 0.53376 | 84.093% | 0.53376 | 1.000× | 1.000× |
| AdamW | Standard NVFP4 | 0.55736 | 83.335% | 0.55475 | 1.358× | 1.356× |
| AdamW | NVFP4 with nearest scales and signs only | 0.56010 | 83.344% | 0.55758 | 1.365× | 1.362× |
| AdamW | MXFP8 first 12 updates | 0.55568 | 83.376% | 0.55247 | — | — |
| Muon + AdamW | MXFP8 | 0.49001 | 85.285% | 0.49001 | 1.000× | 1.000× |
| Muon + AdamW | Standard NVFP4 | 0.50904 | 84.737% | 0.50394 | 1.256× | 1.255× |
| Muon + AdamW | NVFP4 with nearest scales and two-token mixing | 0.50977 | 84.682% | 0.50437 | 1.260× | 1.259× |
| Muon + AdamW | MXFP8 first 12 updates | 0.51148 | 84.663% | 0.50645 | — | — |

The common evaluator leaves +0.02099 AdamW and +0.01393 Muon loss relative to MXFP8 training. Differences in how the final weights are read therefore explain only part of the native gap. The short rotations saved about 0.5% and 0.3% of wall time. With three seeds the evidence supports keeping the control, and cannot establish a universal regression.

### When did the gap appear?

At step 12 standard NVFP4 validation loss differed from MXFP8 by under 0.00001 with AdamW and 0.00285 with Muon. On the original 19,712-target validation window those differences grew to 0.07157 and 0.05547 at step 384. They had fallen to 0.02715 and 0.01938 by step 1,500. The original and middle windows contain different bytes and are evaluations of the same runs.

Among the 30 nonoverlapping 50-update training windows the biggest mean loss gaps were **+0.32513 on steps 51–100 for AdamW** and **+0.15591 on steps 101–150 for Muon**. All three seeds were worse than MXFP8 in each optimizer's peak window. Paired sample standard deviations were 0.27976 and 0.01097. These windows were identified after seeing the curves. They show when a gap was visible, without locating the updates responsible for it.

The follow-up copied all model parameters, master weights, optimizer state and step from MXFP8 after update 12. It kept the standard NVFP4 random stream at the same absolute update and used standard NVFP4 on the remaining 1,488 updates. All six prefixes reproduced the uninterrupted controls, and all final CUDA RNG states matched standard NVFP4. Native loss differences versus standard NVFP4 were +0.00057, +0.00266, −0.00829 for AdamW and −0.00155, +0.00792, +0.00094 for Muon. This follow-up has no throughput qualification.

### Stability and memory

All histories and final optimizer states were finite. The largest pre-clip norms across seeds for MXFP8, standard NVFP4 and short rotations were 9.21, 9.20, 9.21 for AdamW and 16.66, 20.55, 22.72 for Muon. Muon clipped about 99.6% of steps in every arm. The largest Muon pre-clip norm increased even with the shorter transform.

Mean incremental peak allocated memory during setup was 1,216, 1,146 and 1,150 MiB for AdamW and 1,066, 999 and 998 MiB for Muon in the same order. The three graphs coexist. These values measure additional allocation while building each graph, excluding shared inputs and prior graphs. They cannot predict the standalone process peak.

## Experiment

Use the [parallel D512 plan](../../refresh/overlap/plans.json) on the 18.2M six-block bidirectional encoder with RMS prenorm, QK RMSNorm, FP32 rotary tables, BF16 attention and SiTU H1280. Each run sees 16 × 512 positions and 1,232 masked targets per update for 1,500 updates. The initialization and corruption seeds change together. All arms within a seed share initial weights, training bytes and masks. The 315,392-target holdout uses a fixed corruption seed of 19875 at byte indices [239165440,241262592), disjoint from training and the two earlier validation windows. It comes from the same TinyStories shard.

MXFP8 uses MXFP8 QKV, O and SiTU in both directions. Standard NVFP4 uses those four projections in NVFP4 with the corrected SiTU derivative, stochastic gradient scale rounding and a signed 16-token rotation on the SiTU weight-gradient operands. Before the fresh runs, we fixed the two choices by the earlier native loss ranking. Both use nearest rounding for MS-EDEN gradient scales in both SiTU backward orientations. Only the dW copies change rotation span. The block size stays 16. The forward, attention projections, optimizer and learning schedule stay fixed between NVFP4 arms. Graph captures check all six layers, the initial forward readings and the CUDA random stream.

HOME GPU 0 ran AdamW and GPU 1 ran Muon plus AdamW. Each pair followed ABBABAAB, BAABABBA, BAABABBA, ABBABAAB or its complement with four-second gaps. Each sample includes 93 full updates, after 12 warmup updates. Speed is the reciprocal median of the 12 within-group candidate-to-reference wall time ratios across seeds. The 1.25× test requires both wall and CUDA clocks. The timing excludes setup, holdout evaluation and pauses. The sample unit for the p50, p95 and p99 columns is the 93-update mean, with 16 samples per seed and arm.

## Reproduction

Use the [HOME environment](../../directions/gradients/trace/protocol.md), PyTorch 2.15.0+cu132 and CuTe DSL 4.9.0. The [recorded trainer](masked_situ_transfer.py.txt) preserves the source hash from before converting two dictionary constructors to literals. The archive verifier checks the prior development runs against the [original kernel sources](../../refresh/rounding/) when those differ from current code.

```bash
set -e
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
out=$(mktemp -d)
for i in 0 1; do
    export CUDA_VISIBLE_DEVICES=$i
    opt=adamw
    if [ "$i" = 1 ]; then opt=muon; fi
    python -P -m benchmarks.masked_situ_transfer "$opt" "$out"
    python -P -m benchmarks.early_situ_transfer "$opt" "$out"
done
python -P -m benchmarks.report_situ_transfer "$out"
python -P -m pytest -q tests/test_situ_{joint,transfer}.py tests/test_rounding_width.py
```
