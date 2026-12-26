# Per-matrix expert Muon on the 165.6M E128 decoder

[Interactive curves](index.html) · [Protocol](protocol.md) · [Within-seed changes](changes.csv) · [Precision bounds](summary.csv) · [Paired clocks](paired.csv) · [Measured updates](steps.csv)

**Use RMS 0.2 per routed matrix for follow-up E128 studies.** It lowered loss and raised accuracy on both validation splits for all three seeds in both precisions. NVFP4 kept a 1.327× full-step advantage over MXFP8. MXFP8 gained slightly more in loss, so a precision gap remains at equal tokens.

## Learning at equal data

Each of the six new runs trained for 3,000 steps or 98,304,000 targets. We matched each run to the original shape-scaled control by seed, initialization and byte order. Each split contains 524,288 disjoint validation targets from the same corpus. Entries are three-seed means in nats per byte and percent correct at step 3,000.

| Split | Training and evaluation | Shape loss | RMS loss | Shape accuracy | RMS accuracy |
|---|---|---:|---:|---:|---:|
| Primary | NVFP4 | 0.57356 | 0.56351 | 81.637% | 81.973% |
| Primary | MXFP8 | 0.56524 | 0.55399 | 81.892% | 82.231% |
| Adjacent | NVFP4 | 0.50603 | 0.49483 | 83.596% | 83.975% |
| Adjacent | MXFP8 | 0.49633 | 0.48420 | 83.922% | 84.295% |

The gains persisted when averaging steps 2,600 through 3,000 at 100-step intervals. Primary loss fell by 0.01056 for NVFP4 and 0.01197 for MXFP8. On that split, the final native NVFP4 loss gap increased from 0.00832 to 0.00951.

The [frozen criteria](../protocol.md) require the one-sided 95% upper bound for excess loss below 0.009665 and the lower bound for accuracy above −0.2942 percentage points. The comparison uses equally normalized MXFP8 training and evaluation. Each row uses three paired seeds. Evaluation precision changes only after training.

| Split | NVFP4 model evaluation | Mean excess loss | Upper bound | Mean accuracy gap, pp | Lower bound, pp | Both pass |
|---|---|---:|---:|---:|---:|---|
| Primary | Native | 0.00951 | 0.01005 | −0.258 | −0.318 | No |
| Primary | Final block MXFP8 | 0.00822 | 0.00869 | −0.211 | −0.254 | Yes |
| Primary | All blocks MXFP8 | 0.00702 | 0.00705 | −0.168 | −0.219 | Yes |
| Adjacent | Native | 0.01063 | 0.01172 | −0.321 | −0.354 | No |
| Adjacent | Final block MXFP8 | 0.00928 | 0.01060 | −0.283 | −0.343 | No |
| Adjacent | All blocks MXFP8 | 0.00807 | 0.00940 | −0.247 | −0.298 | No |

Native NVFP4 missed both bounds on both splits. Evaluating in higher precision helped every seed, with a remaining gap even when scoring all four blocks in MXFP8.

## Time to quality

On primary validation, normalized NVFP4 first matched or beat its own shape-scaled endpoint on both metrics and stayed there at steps 2,700, 2,700 and 2,800. MXFP8 did so at step 2,600 on all three seeds. These exploratory crossings use the 100-step grid without interpolation. Historical clocks exclude the first 12 setup updates.

With both recipes normalized, NVFP4 had lower loss and higher accuracy in all 15 late GPU-time comparisons. Each comparison gives MXFP8 the first checkpoint at or after the NVFP4 time. At the last checkpoint NVFP4 finished 3,000 steps before MXFP8 reached 2,300. NVFP4 led by 0.01130 nats and 0.356 accuracy points on average at those checkpoints. The five observations per seed are correlated, and the faster model consumed more tokens.

[Step-matched scores](scores.csv) · [GPU time to original endpoint](time_to_control.csv) · [Matched time](matched_time.csv) · [Training clocks](timing.csv)

## What changed

The [E32 result](../../selection/decoder/muon/rms/cute/README.md) covered a 49M model with D512, 32 experts and only the routed weights on Muon. Here the model has four D768 blocks, 12 heads, 128 experts per block, top four, H128 routed SiTU and an H512 shared expert. Each step consumes 64 sequences of 512 targets. Both recipes use prenorm, QK normalization, FP32 RoPE and a BF16 attention core. The attention projections and both expert branches use the indicated training precision in forward and backward.

The earlier [matched E128 controls](../README.md) multiply each routed direction by 0.2 × √768. The new rule scales each logical gate, up and down separately to RMS 0.2 after five Newton–Schulz iterations. Both use a fixed LR of 0.0003 and separate weight decay. Dense Muon parameters retain their existing shape multiplier. Embeddings, norms, router and other non-Muon parameters retain AdamW. The comparison isolates one intervention on the routed experts. There is no change to public defaults.

The D768 kernel uses 512 threads per matrix. It reduces the rounded direction in FP32, updates the master and writes the BF16 source. For NVFP4 that source reuses the dead lookahead buffer. The existing 4/6 packer creates both directions with the previous maximum, then grouped publication updates the scales. The [E32 fused publisher](../../selection/decoder/muon/rms/cute/README.md) uses a different tile layout. These timings include the separate D768 encoding pass.

## Measured routed updates

We replayed seed 721 on GPU 0 and matched the first 1,000 training records of each rule and precision. At five sampled steps we subtracted the decayed FP32 master from the new master, divided by the base LR and computed the aggregate RMS across all 1,536 equally sized logical matrices. The [matrix and layer breakdown](steps.csv) also reports the distribution and relative step sizes.

| Training and rule | Step 1 | Step 10 | Step 100 | Step 500 | Step 1,000 |
|---|---:|---:|---:|---:|---:|
| NVFP4 shape | 0.0800 | 0.0655 | 0.1159 | 0.1823 | 0.1823 |
| MXFP8 shape | 0.0579 | 0.0592 | 0.1040 | 0.1785 | 0.1801 |
| NVFP4 per matrix | 0.2000 | 0.2000 | 0.2000 | 0.2000 | 0.2000 |
| MXFP8 per matrix | 0.2000 | 0.2000 | 0.2000 | 0.2000 | 0.2000 |

Equal absolute RMS still gives different steps relative to the weights. The down projection starts at weight RMS 0.00622 due to depth scaling by 1/√8, versus 0.01759 for gate and up. At the first normalized NVFP4 update the mean relative change is 0.965% for down and 0.341% for gate and up. At step 1,000 the respective figures are 0.464%, 0.284% and 0.283%.

The size correction is greatest near initialization and larger on the MXFP8 arm. A constant LR increase cannot reproduce this schedule. The [E32 shared-scale test](../../selection/decoder/muon/rms/global/README.md) separated total step size from redistribution between matrices at D512. This E128 study tests the combined effect only.

## Full-model timing

GPU 0 replayed seed 721 for 900 training updates with all four models resident. The first 100 updates warm each model. Sixteen 50-update windows per arm measure the following 800 steps. Four groups rotate precision with ABBABAAB, BAABABBA, BAABABBA and ABBABAAB and alternate optimizer order within each precision. Groups have four-second gaps. Every model uses the same examples at the same step. History and step-900 primary validation scores matched the GPU 1 studies exactly across all four arms.

| Training precision | Expert rule | Forward ms | Backward ms | Optimizer ms | Step ms |
|---|---|---:|---:|---:|---:|
| NVFP4 | Shape | 9.280 | 13.233 | 6.118 | 28.577 |
| NVFP4 | Per matrix | 9.066 | 13.245 | 6.693 | 28.985 |
| MXFP8 | Shape | 11.830 | 20.152 | 6.246 | 38.215 |
| MXFP8 | Per matrix | 11.721 | 20.127 | 6.529 | 38.414 |

Phase times are GPU event medians sampled on the final update in each window. Step times are medians of full-window wall time per update, including training metric readback, clipping, updates and range checks. They exclude setup, evaluation and pauses. The phases and totals have different sampling. The [raw clocks](paired.json) and [percentiles](paired.csv) include all groups.

With matched per-matrix scaling NVFP4 reached **1.327× MXFP8** in full training, versus 1.333× with the shape rule. Both comparisons favored NVFP4 in all four groups. Ratios use the median of the paired group medians. The measured full-step change from normalization was +1.2% for NVFP4 and +0.5% for MXFP8. NVFP4 had one group favoring per-matrix scaling. Small timing changes remain sensitive to clocks and allocation order. The four-way run needed about 29 GiB in aggregate. A first attempt exhausted VRAM when evaluating with four graphs still alive. The completed run releases training graphs before scoring and verifies those scores against GPU 1.

## How to reproduce

Use the same [software and byte file](../../../method.md), the two HOME RTX 5090s and an empty output directory. Run the probe after seed 721 is saved. The reports default to the archived data. The probe report accepts both raw and compressed files.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.train_situ_wide_rms "$out"
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.compare_situ_wide_rms "$out/paired.json"
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.probe_situ_wide_rms "$out"
python -P -m benchmarks.report_situ_wide_rms "$out" --verify-data
python -P -m benchmarks.report_situ_wide_steps "$out"
python -P -m benchmarks.plot_situ_wide_rms "$out"
```
