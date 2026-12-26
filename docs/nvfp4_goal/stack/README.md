# Combined numerical screen

Predeclared for the six-layer 32M model before its combined runs. Reuse the projection pilot seeds 711–713, optimizer and schedule, data digests, validation and RMS architecture. Compare SiTU + both attention projections in MXFP8 with the same three in NVFP4 using fixed projection factors, dynamic SiTU factors, RHT16, paired derivative and joint dY. Use joint BF16 readout as an additional diagnostic. Change neither attention core nor the input and output layers.

Use one sample standard deviation across the prior three independent initializations with MXFP8 projections and BF16 SiTU as a provisional resolution for the 600-step screen. AdamW has margins of +0.009889 nats and −0.38476 accuracy points. Muon has +0.005231 and −0.12148 points. Compare mean paired differences. An exploratory noninferiority check also requires the one-sided 95% t limits for both differences to lie inside these margins. Three seeds cannot establish long-run stability. Re-estimate variability on each new architecture before its candidate runs.

## Experiment

Each run trains a 32M-parameter six-layer byte language model for 4,915,200 targets. Batches have 16 sequences of 512 targets. The final 131,072 targets are disjoint and frozen. The hidden width is 768, SiTU width is 1280 and the 12 attention heads use 64 channels. All runs keep BF16 causal attention, RoPE, QK norm, no sink, the embedding and output head and the post-sublayer norms. Only the two prenorm sites per layer change between the rows. The BF16 base module remains in the model as the owner of the parameters. In the logs, `mode` describes that source module. The actual arithmetic is specified by `stack`, `mlp` and `projections`.

The MXFP8 path uses the saved SiTU control and the vectorized projection winner. NVFP4 uses the RHT16 paired derivative, joint dY preparation, dynamic SiTU weights, the K128 projection winner and fixed outer projection factors. Both use the same token order, initialization, clipping threshold and schedule. The NVFP4 random draws use PyTorch's seeded device generator. There is no dropout or stochastic data augmentation. Common readout temporarily switches both SiTU and projections to BF16.

Each validation checks native weights and a common BF16 readout. The final native evaluation additionally probes projection inputs at all six layers and counts absolute values above the 14 and 21 grid limits. This tests range on held-out data after 600 updates. It cannot detect temporary spikes during training, loss of resolution below the limits or clipping caused by a local scale choice. Peak allocations are measured over intervals of 100 steps. The reported rates use medians over steps 101–600 and exclude validation and initial compilation. Paired precision arms ran on different HOME boards and whole-model throughput is descriptive.

Reproduce in a new directory with the same TinyStories cache.

```bash
out=$(mktemp -d)
for norm in rms tanhnorm dyt; do
    for arm in mx fixed; do
        python -m benchmarks.train_eden_projection "$out" "$arm" --stack --prenorm "$norm"
        python -m benchmarks.train_eden_projection "$out" "$arm" --stack --prenorm "$norm" --muon
    done
done
python -m benchmarks.report_eden_training "$out/stack"
python -m benchmarks.report_eden_stack "$out/stack"
```

## Results at equal tokens

All 36 runs completed. [Per-seed pairs](matched.csv) match initial weights, data, optimizer and step-zero common readout. [Grouped results](summary.csv) include the one-sided limits, clip frequency, gradient norms, peak allocations, range probes and descriptive throughput. Loss differences are NVFP4 minus MXFP8 in nats per target. Accuracy is the percentage of held-out bytes predicted correctly. Each row averages three seeds.

| Optimizer | Prenorm | MX loss | NV loss | Gap | BF16 readout gap | MX acc | NV acc | MX / NV peak GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| AdamW | RMSNorm | 1.03801 | 1.04831 | +0.01031 | +0.00760 | 68.399 | 68.175 | 2.07 / 1.75 |
| AdamW | TanhNorm | 1.03830 | 1.04636 | +0.00806 | +0.00544 | 68.486 | 68.208 | 2.08 / 1.77 |
| AdamW | DyT | 1.01592 | 1.01555 | −0.00037 | −0.00304 | 69.064 | 69.118 | 2.07 / 1.75 |
| Muon | RMSNorm | 0.91532 | 0.93890 | +0.02358 | +0.01902 | 72.055 | 71.404 | 1.94 / 1.63 |
| Muon | TanhNorm | 0.91594 | 0.94096 | +0.02502 | +0.01992 | 72.058 | 71.293 | 1.95 / 1.65 |
| Muon | DyT | 0.92296 | 0.94567 | +0.02271 | +0.01788 | 71.799 | 71.048 | 1.94 / 1.63 |

**No row passed the predeclared uncertainty check.** AdamW with DyT had the closest means. Per-seed loss gaps were −0.00822, +0.00244 and +0.00467. The upper loss limit was +0.01124 and the lower accuracy limit was −0.481 points. The data support a larger replication. DyT improved both AdamW arms, so the absolute gain alone cannot establish precision-specific stabilization.

Muon achieved the lowest absolute loss with RMSNorm. The NVFP4 deficit remained on every Muon seed across all three variants, including on BF16 readout. The two precisions clipped on every Muon step versus 18.5–22.4% for AdamW. The optimizer comparison is conditional on this shared clipping recipe and step schedule. Isolate projection and MLP precision independently in a follow-up before attributing the deficit to either one.

Across the 18 NVFP4 final evaluations, all 21,743,271,936 observed input values were below 14. The maximum was 6.90625. The maximum projection weight was 0.126953125, below the first weight limit of 1.75. The range probe provides no evidence of saturation from the fixed outer scale on this validation set. Each activation is counted separately at each layer and evaluation. The held-out examples repeat across arms.
