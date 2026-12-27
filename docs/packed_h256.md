# H256 directional expert weights

[Raw timings and tuner selections](packed_h256.json.gz) · [Original encoder comparison](packed_shapes.md) · [Optimizer API](packed_training.md)

With native routing on both arms, forward plus backward reached 1.257–1.270× over the MXFP8 recipe. Full updates reached 1.138–1.202×. The optimizer alone takes 46.44 ms of the 86.97 ms E100 Muon step. All eight pairs completed with zero delayed-scale repairs. The benchmark selects the native router explicitly. Library defaults are unchanged.

## Which scale is shared?

With delayed publication, each expert weight bank shares an FP32 outer factor across its two layouts. The FP4 codes and E4M3 block scales are fitted independently. Muon does this in its last matrix product and AdamW in its update kernel. Both start from the same BF16 rounding of the updated FP32 master in registers. Each 16-value group chooses between the 4 and 6 grids by squared error. No decoded forward operand feeds the backward quantizer.

In the ordinary H128 square path, one 16×16 tile chooses one scale and the backward operand transposes the same codes. This preserves exact transposition of the decoded matrix. It can increase error relative to the original weights. The delayed H128 optimizer uses that layout with a different quantizer. The earlier [E128 training replay](packed_gram.md) therefore gives no evidence of loss parity for shared square scales.

Measured on 8×768×128 BF16 down weights initialized with a normal of standard deviation 0.02 truncated at ±0.04, seed 711, with the same outer factor of peak / 768.

| Fit | Forward relative L2 | Backward relative L2 | Exact decoded transpose |
|---|---:|---:|:---:|
| Shared 16×16 | 10.81% | 10.81% | Yes |
| Independent 1×16 | 8.75% | 8.77% | No |

The [full-bank tests](../tests/test_optimizer_packing.py) exercise both E60 and E100. For one synthetic update, each fused writer matched the separate RTX update bit for bit on the FP32 master, moment buffers and BF16-rounded peak. Fresh independent encoding of that same rounded master with the published outer scale reproduced every byte of both layouts. These checks isolate the implementation of the optimizer writer from the choice of quantization recipe.

## Expert ablation

Standalone CUDA graphs on two RTX 5090s, with fixed assignments. Median of seven windows of five replays per phase. These timings exclude routing, optimizer updates and weight publication. Each cell gives forward / backward microseconds.

| Workload | Previous | Hidden route gradients and RHT16 | Also publish both orientations |
|---|---:|---:|---:|
| E60 | 257 / 869 | 222 / 637 | 205 / 609 |
| E100 | 287 / 1021 | 253 / 729 | 220 / 655 |

The middle arm also uses input scatter, 128-channel panels, wide strip derivatives and combined peak reductions. The last arm adds optimizer-prepared dX panels, skips backward weight reconstruction and uses delayed outer scaling. The dW path keeps its paired activation and gradient transform. The isolated runs use initial scales. Most of the backward gain comes from the middle arm.

Relative L2 error against the FP32 SiTU calculation on a fixed sample with E8, D512, H256, top four and 256 rows per expert. Gradients are compared at the leaf dtype. The reference uses the same inputs, routes and upstream gradient.

| Path | Output | dX | dGateUp | dDown | dRoute |
|---|---:|---:|---:|---:|---:|
| Previous | 21.40% | 25.67% | 25.71% | 23.56% | 21.63% |
| Hidden and RHT16 | 21.40% | 25.76% | 25.82% | 23.57% | 25.54% |
| Both orientations | 21.40% | 22.32% | 24.33% | 23.57% | 23.57% |

The input gradient improved. The route gradient recovered only part of the accuracy lost by taking its dot product in hidden space. This is one synthetic sample. H256 convergence remains untested.

## Full encoder updates

The paired arms use MXFP8 SwiGLU and NVFP4 SiTU with different projection precision. Both use MXFP8 bidirectional attention, QK RMSNorm, packed prenorm, FP32 rotary tables and FP32 masters and moments. E60 has 15,360 tokens at width 768 across eight layers. E100 has 12,800 tokens at width 1024 across twelve layers and a shared expert of width 256. Both use top four, sequence length 512, five per-sample Sinkhorn iterations and five pricing iterations with pooled repair.

The native schedule uses warp-based fused pricing, CuTe metadata, cached quota repair with early exit and warp-based packed row reduction. Both arms use the same router within each run. The change can alter floating-point reductions, assignments and training trajectories. No E128-specific gate bias or shortened price budget is applied.

| Model | Optimizer | Router | MXFP8 ms | NVFP4 ms | Paired speedup | Group range | F+B speedup | Update ms, MX / NV |
|---|---|---|---:|---:|---:|---:|---:|---:|
| E60 | Muon | stock | 51.04 | 46.44 | 1.096× | 1.096–1.108 | 1.150× | 14.61 / 15.62 |
| E60 | Muon | native | 40.46 | 35.08 | 1.156× | 1.153–1.160 | 1.257× | 14.56 / 14.18 |
| E60 | AdamW | stock | 44.53 | 38.40 | 1.165× | 1.129–1.169 | 1.181× | 7.31 / 6.93 |
| E60 | AdamW | native | 32.50 | 27.45 | 1.193× | 1.185–1.208 | 1.270× | 7.32 / 6.91 |
| E100 | Muon | stock | 119.32 | 107.24 | 1.113× | 1.111–1.115 | 1.165× | 48.31 / 46.66 |
| E100 | Muon | native | 98.97 | 86.97 | 1.138× | 1.135–1.138 | 1.262× | 48.33 / 46.44 |
| E100 | AdamW | stock | 91.82 | 79.54 | 1.150× | 1.146–1.155 | 1.195× | 23.29 / 21.67 |
| E100 | AdamW | native | 72.58 | 60.44 | 1.202× | 1.199–1.202 | 1.268× | 23.30 / 21.11 |

Each row interleaves three warmup updates per arm, then ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four seconds between groups. The two latency columns use 16 synchronized wall times per arm. The ratio is the reciprocal of the median of four within-group NV/MX ratios. Phase columns use six additional CUDA event measurements. Router comparisons across rows are separate launches. Muon ran on GPU 0 and AdamW on GPU 1. The 1B harness stages independent histories outside timing to fit both arms. The native 1B AdamW run also stages the packed weights’ FP32 masters outside timing. A [graph replay check](../tests/test_packed_benchmark.py) compared every moment and master against independent optimizers after each of 16 steps on a small linear layer. These times represent resident updates and exclude host swapping. See [measurement details](packed_shapes.md). These synthetic updates exclude validation and saves.

All ten candidates passed the first-layer tuning checks on both shapes. E60 retained the initial schedule. E100 selected the striped 64×64×128 dY tile. The schedule search preserves the quantization rule.

## Reproduction

```bash
python -m benchmarks.packed_h256 precision.json numerics
python -m benchmarks.packed_h256 isolated.json 303
python -m benchmarks.packed_recovery ./runs dual303 \
  mx+clip+release+whole+prenorm+native+head \
  clip+release+whole+prenorm+native+head+dual --model moe303 --optimizer Muon
```

For AdamW remove `+head` in both arms. For the stock router remove `+native` in both. Use a distinct output tag per run. For E100 use `1b` in the isolated benchmark and `--model moe1b` in the paired benchmark with `PYTORCH_ALLOC_CONF=expandable_segments:True`. The delayed H256 search tries up to ten schedules, including derivative width, dY and partner tiles, gate pipeline and product K tiles. Candidate outputs and gradients must match the seed exactly under replayed randomness.
