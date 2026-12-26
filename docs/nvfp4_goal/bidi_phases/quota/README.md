# Quota repair inside bidirectional forward

[Phase tables](../README.md) · [96 repair traces](repair.csv) · [Paired update results](updates.csv)

On GPU 0 the E32 NVFP4 graph takes an average of 26.08 repair rounds across six layers, with five quota launches per round. E128 takes 50.17 rounds across four layers, with ten quota launches per round. Both have 1,024 assignments per expert. The models differ in width, batch, overlap and trained routing scores.

The E32 quota selectors take 217 µs and other quota kernels take 121 µs per update. On E128 those figures are 639 and 931 µs. The elapsed spans from first to last loop condition sum to 677 µs and 2,950 µs respectively. Those spans include proposals, loop control, idle time and potentially overlapping work. Adding them to the main tables would double count time.

## Five launches on E128

Using 2,048 reserved keys per expert with overflow storage slowed NVFP4 on both boards. AdamW median forward rose from 9.21 to 10.65 ms. Muon forward rose from 9.72 to 14.55 ms. The paired complete-update speed ratios were 0.944× and 0.851×, slower in all eight timing groups. Keep the existing segmented E128 path. The traces above describe that path. We did not measure the frequency of overflow in the experimental schedule.

Each experiment replayed 12 warmup and 512 timed updates on seed 741. The three graphs shared the same starting weights and data. Each reproduced its own precision's recorded history. The two NVFP4 schedules also matched optimizer state, RNG and validation at steps 12, 140, 268, 396 and 524. The third graph used MXFP8 with direct bins. The comparison against the live NVFP4 control isolates the schedule change. The MXFP8 graph has no live segmented MXFP8 control here.

## Isolated selector experiments

On synthetic E32 proposals, publishing the stop flag inside the radix scan saved 3.2% on [GPU 0](radix0.json) and 2.4% on [GPU 1](radix1.json) across all five stages. Even if the same percentage held across the 338 µs of traced E32 quota work, it would save about 11 µs on GPU 0 before overlap. Doubling cached keys alone did not help E32. The E128 measurements here compare direct-bin variants only. The segmented training control remains faster than the original direct bins. Both boards passed the nine quota tests and each replay matched the stable Torch reference. No new schedule is enabled by default.

The [probe](../../../../benchmarks/probe_quota_radix.py) uses the paired_bench helper from the GPU benchmarking skill. Run it with that script directory on PYTHONPATH and pass --reverse on board 1. Reversing model order changes the synthetic sample stream across boards. Compare schedules within each board.

## Reproduction

Use the [phase protocol](../README.md#reproduction) and a fresh output directory. Run the first command once per board with one GPU visible, then run the second once with both JSON records present. The raw directory contains the four SQLite traces from the phase protocol.

```bash
python -P -m benchmarks.compare_bidi_quota "$i" "$out/binos$i.json" --control nv
python -P -m benchmarks.report_bidi_quota "$out" --raw "$b"
```
