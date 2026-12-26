# Does the late precision benefit persist?

[Training curves](index.html) · [Five-evaluation averages](windows.csv) · [Step timings](timings.csv) · [Time to loss thresholds](thresholds.csv) · [Protocol](protocol.md)

For the 16-block Muon decoder I would keep V, O and down in NVFP4 by default. Raising their forward precision in the final four blocks had a small early advantage. By 3,000 updates the direction differed between seeds. The extra training time was consistent on both boards.

Each row averages two seeds, each measured over the last five evaluations ending at the indicated step. Loss changes are in nats per byte against the all-NVFP4 projection control within that window. A negative change favors the candidate.

| End update | Training targets | NVFP4 loss | MXFP8 change | BF16 change |
|---:|---:|---:|---:|---:|
| 1,000 | 4.096M | 0.94266 | −0.00147 | −0.00163 |
| 2,000 | 8.192M | 0.83454 | +0.00190 | −0.00011 |
| 3,000 | 12.288M | 0.77860 | +0.00096 | −0.00045 |

| V/O/down forward | Final-window accuracy | Loss change, seed 713 | Loss change, seed 714 | Common BF16 loss change | Step time change by board |
|---|---:|---:|---:|---:|---:|
| NVFP4 | 75.963% | 0 | 0 | 0 | 0 |
| MXFP8 | 75.927% | +0.00217 | −0.00025 | +0.00141 | +2.22%, +2.20% |
| BF16 | 75.971% | +0.00187 | −0.00278 | +0.00005 | +2.61%, +2.65% |

The common readout evaluates each trained model with BF16 hidden linears and SiTU. It helps separate a forward-only validation effect from a better learned representation. We see little evidence of a persistent training benefit. All three recipes reached a five-evaluation mean below 0.78 at the same measured point, step 2,600, on both seeds.

These runs have a 300-step warmup. The separate [short screen](../README.md) used 100 steps and different seeds. Even at the same token count, their absolute losses should not be pooled. The interactive dashboard also shows the three-evaluation summaries from that earlier protocol. The tables here use five evaluations throughout.
