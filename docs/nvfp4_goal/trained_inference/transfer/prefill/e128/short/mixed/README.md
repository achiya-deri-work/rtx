# Mixed precision for short E128 prefill

**Keeping the last QKV projection and final shared and routed experts in MXFP8 recovered 29–48% of the loss gap to full MXFP8.** With this placement the model ran 3.2–5.9% faster than full MXFP8 across 64 rotating inputs and 2.4–5.0% faster on the first input. Accuracy rose in all four comparisons with full NVFP4, though only one of the four intervals excludes zero. This is an experimental placement on two trained checkpoints. The public defaults are unchanged.

[Quality and intervals](quality.csv) · [Rotating inputs](inputs.csv) · [Timing groups](groups.csv) · [Fixed input](timings.csv) · [Reproduction](reproduce.md)

## Throughput relative to packed MXFP8

Each column uses one [NVFP4-trained checkpoint](../README.md) and one sequence per batch. The ratios include device input copies and the complete causal forward pass through logits. MiB counts resident model parameters and buffers for a single snapshot. Temporary memory and captured graph pools are excluded.

| Placement | MiB | AdamW 128 | AdamW 512 | Muon 128 | Muon 512 |
|---|---:|---:|---:|---:|---:|
| All NVFP4 | 89.92 | 1.059× | 1.070× | 1.059× | 1.072× |
| Final QKV | 90.71 | 1.063× | 1.064× | 1.056× | 1.068× |
| All QKV and O | 94.14 | 1.033× | 1.035× | 1.038× | 1.030× |
| Final QKV and final experts | 108.12 | 1.032× | 1.047× | 1.033× | 1.059× |
| All QKV and O plus final experts | 111.54 | 1.017× | 1.026× | 1.022× | 1.018× |
| BF16 QKV and O | 102.86 | 1.034× | 1.036× | 1.041× | 1.038× |
| All MXFP8 | 163.75 | 1.000× | 1.000× | 1.000× | 1.000× |

Named layers use MXFP8 unless marked BF16. Other projections and SiTU experts stay NVFP4. The attention core stays BF16 throughout. The benchmark composes warmed frozen modules inside `rtx.inference()`. Packed MXFP8 experts use a benchmark implementation. The table describes the measured placements, with no new precision option in the public API.

We used [four sets of sixteen inputs](inputs.md), with four interleaved timing groups per set. Each entry is the median of the four set medians. A consistent win requires at least 1.02× and all sixteen groups favoring the candidate. All QKV and O plus final experts missed at AdamW 128 (15/16) and Muon 512 (16/16). All other candidates passed every rotating case. Small differences between candidates are indirect comparisons against MXFP8.

The [first-input test](protocol.md) repeated a single sequence without input copies. Only final QKV and final QKV plus final experts passed the speed criterion in all four cases. With all QKV and O in MXFP8, the two 128-token cases measured 1.009× and 0.995×. Routing can change with inputs and upstream precision. The two timing protocols also differ in input staging, so these measurements cannot isolate the cause of that variation.

## Held-out quality

Recovery divides the loss reduction from full NVFP4 by the loss difference between full NVFP4 and full MXFP8. Positive accuracy differences favor the mixed model. All intervals below are for final QKV and final experts compared with NVFP4.

| Checkpoint | Tokens | Gap recovered | Loss change [95% interval] | Accuracy change in percentage points [95% interval] |
|---|---:|---:|---|---|
| AdamW | 128 | 48.1% | -0.001214 [-0.001594, -0.000830] | +0.0389 [-0.0175, +0.0938] |
| AdamW | 512 | 37.9% | -0.000698 [-0.000868, -0.000529] | +0.0156 [-0.0101, +0.0420] |
| Muon | 128 | 29.0% | -0.001126 [-0.001653, -0.000584] | +0.0763 [+0.0198, +0.1358] |
| Muon | 512 | 38.4% | -0.001003 [-0.001195, -0.000810] | +0.0015 [-0.0254, +0.0292] |

Full MXFP8 had the lowest loss throughout. Among mixed options, all QKV and O with final experts recovered the most loss in each case (60–68%), with a 0.0069 percentage point accuracy regression at AdamW 128. All QKV and O alone recovered 42–48% with higher observed accuracy in all four cases. Final QKV alone recovered 10–30% and reduced accuracy in two cases.

We scored all 1,024 held-out windows per checkpoint and length. The 128-token sequences are prefixes of the 512-token sequences. The 95% intervals use 10,000 paired bootstrap draws of whole windows. They measure sampling uncertainty on these checkpoints, with no correction for multiple comparisons. Each optimizer has one seed (711) on its own HOME RTX 5090. Avoid inferring optimizer effects or generalizing to token-by-token decoding.

Both timing passes reused the same tuning journals without new trials. We checked earlier eager and compiled hashes and scores wherever available. For all 1,792 rotating combinations of input, length, checkpoint and precision, CUDA Graph outputs matched the compiled model exactly, scores matched the corresponding evaluation windows and hashes survived timing.

Raw fixed-input records for [AdamW](run0.json.gz) and [Muon](run1.json.gz) contain per-window scores. Rotating records for [AdamW](inputs0.json.gz) and [Muon](inputs1.json.gz) contain per-input hashes and paired timings.
