# Native scale loads and ping-pong SiTU on SM120

The [current-step scale reduction study](dense_situ_peaks.md) uses these gate schedules as its controls.

The dense experimental NVFP4 SiTU gate now has two ways to load scales with TMA. The first keeps the existing warp layout. The second alternates two four-warp groups, each with its own SiTU and 4/6 epilogue. The input width K determines how much time the next matrix multiplication has to cover the previous epilogue.

## Full training layer

Times in µs include forward packing, reductions, SiTU, saving BF16 preactivations, the down projection and, for F+B, the complete MS-EDEN backward including random draws. These are isolated, compiled synthetic layers. Normalization, optimizer, MoE and compilation time are excluded. Output width equals input width.

| Tokens × K × hidden | GPU | Gate | Previous F | New F | F speedup | Previous F+B | New F+B | F+B speedup |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 2048 × 768 × 256 | 1 | TMA | 28.61 | 26.51 | 1.079× | 87.03 | 85.11 | 1.023× |
| 4096 × 512 × 1280 | 1 | TMA | 51.44 | 49.56 | 1.038× | 174.45 | 172.11 | 1.014× |
| 8192 × 768 × 1536 | 0 | TMA | 133.46 | 122.89 | 1.086× | 465.60 | 454.42 | 1.025× |
| 8192 × 1024 × 2560 | 0 | TMA | 240.31 | 218.11 | 1.102× | 788.18 | 766.78 | 1.028× |
| 4096 × 1536 × 3072 | 1 | Ping-pong | 223.20 | 191.69 | 1.164× | 665.69 | 626.01 | 1.063× |
| 4096 × 2048 × 3072 | 0 | Ping-pong | 301.67 | 244.28 | 1.235× | 865.74 | 799.14 | 1.083× |

[GPU 0 measurements](dense_situ_pingpong/gpu0-pairs.json) · [GPU 1 measurements](dense_situ_pingpong/gpu1-pairs.json) · [Controls](dense_situ_pingpong/control.json) · [Candidates](dense_situ_pingpong/candidate.json)

The four original shapes reuse the [previous staged schedules](dense_situ_forward.md). The two extra widths reuse the K=1024 control settings with the new dimensions. These schedules were held fixed and were not independently retuned. Within each pair only the gate path changes, including its required packing and backward reads. The compiled layer uses fullgraph Inductor, Torch 2.15.0+cu132 and CuTe DSL 4.9 on HOME RTX 5090s. Seed 713. The `previous` comparison uses ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps and eight fresh F+B replays per sample. Speedups divide arm medians. Every group's forward and full-pair median favored the candidate on all six shapes. The separate `mx` arm uses regional NVFP4 forward with MXFP8 backward.

All six cases matched outputs, dX, gate/up gradients and down gradients elementwise with identical random draws. Replays passed finiteness and gradient cosine checks against an FP32 reference on both regular inputs and inputs with every 32nd row multiplied by 12. This study measures layer behavior. The existing [training results](dense_situ_convergence.md) predate the new schedules.

## Design and evidence

- X and gate/up weights are packed directly into native 128-row scale blocks. Each warp handles four 64-value strips and writes 16 adjacent scale bytes. Aligned inputs use 128-bit loads with a scalar fallback. [Packing screen](dense_situ_pingpong/packs.json) uses X, G and W for input, gate/up and down. The combined coalesced and vectorized layout is labeled covec. Down keeps its previous layout.
- Public gate/up parameters remain two logical matrices. The packed copy pairs each gate row with its up row. Backward restores logical row order during the existing transpose before applying the randomized Hadamard transform. This keeps the same signs and adds no separate repacking launch.
- The [first prototype](dense_situ_pingpong/trial1320.json) serialized epilogues through a single shared tile. The [private scratch trials](dense_situ_pingpong/priv3210.json) split the 128×64 hidden tile in half. Each group reuses its own 16 KiB scratch across two passes. The selected schedule uses three K128 stages, two halves, and no unrolling of the hidden packing loop. The three fields in 3_1_2 are stages, epilogue unroll and halves. The optional fourth field specifies K tile size. A narrower scratch prototype initially failed a byte check because its column permutation exceeded the strip width. The corrected screen passed and that four-strip variant was excluded.
- The [regular TMA gate](dense_situ_pingpong/native1320.json) uses three K128 stages and four-way unrolling. In the [width screen](dense_situ_pingpong/grow345.json), this is t3_4. The isolated K=2048 gate took 174.47 µs with the staged control, 124.09 µs with regular TMA and 112.24 µs with ping-pong. Isolated screens exclude packing.
- The [intermediate profile](dense_situ_pingpong/intermediate-report.json) used 12 Nsight Systems replays on GPU 0 and per-node Nsight Compute replay on GPU 1 before coalescing scale writes. On the first three shapes regular TMA used 72 registers per thread with 35% occupancy. At K=1024 ping-pong used 168 registers with 18% occupancy. Neither recorded local load or store sectors. The intermediate paired results cover [small TMA](dense_situ_pingpong/tmasmall-pairs.json), [large TMA](dense_situ_pingpong/tmabig-pairs.json) and [large ping-pong](dense_situ_pingpong/pingpongbig-pairs.json).

A [separate GPU 0 comparison](dense_situ_pingpong/wide-direct.json) tested the regular TMA path against the staged control on the two additional shapes. At K=1536 it shortened forward from 232.21 to 197.93 µs (1.173×) and the training pair from 690.51 to 658.66 µs (1.048×). At K=2048 it shortened forward from 302.26 to 246.86 µs (1.224×) and the training pair from 864.86 to 805.27 µs (1.074×). Use the next table to compare schedules directly.

## Isolating the scheduling gain

In these GPU 1 pairs both gates consume the same packed layout. Each comparison changes only the GEMM schedule, with the same seed, replay counts and ordering as above. They include backward and use separate runs from the first table. [K=1024–2048](dense_situ_pingpong/direct.json) · [K=3072–4096](dense_situ_pingpong/long.json)

| Tokens × K × hidden | Regular TMA F µs | Ping-pong F µs | Ping-pong F speedup | Ping-pong F+B speedup |
|---|---:|---:|---:|---:|
| 8192 × 1024 × 2560 | 210.37 | 222.28 | 0.946× | 0.988× |
| 4096 × 1536 × 3072 | 190.25 | 193.72 | 0.982× | 0.995× |
| 4096 × 2048 × 3072 | 237.33 | 237.75 | 0.998× | 1.001× |
| 4096 × 3072 × 3072 | 327.24 | 311.94 | 1.049× | 1.018× |
| 4096 × 4096 × 3072 | 420.97 | 402.11 | 1.047× | 1.013× |

The isolated K=2048 advantage disappeared in the full training graph. The two longer reductions favor ping-pong in all four groups, with a smaller effect on the full pair. The threshold is an initial search choice based on these shapes and GPUs. Other token counts, hidden widths and devices may move it.

### Autotuning

The experimental SiTU tuner starts with regular TMA and adds ping-pong as a candidate at K ≥ 2048 when there are more gate tiles than SMs. At K ≥ 3072 with at least two full waves it starts with ping-pong. The original staged path remains available. A gate tile contains 128 rows and 64 hidden channels. The tuner uses training graph timing for selection and the kernel context revision is 9. The explicit SiTU schedule defaults are unchanged. [Starting gate choices with the measured backward settings](dense_situ_pingpong/selected.json)

### Reproduction

Run the six primary comparisons from the repository root on an idle SM120 device. For the same GPU split, select rows 3, 4 and 6 on GPU 0 and rows 1, 2 and 5 on GPU 1 in the first table. For the scheduling comparison use the last five shapes from the starting choices and change only `gate_path` between `tma` and `pingpong`. The direct runs timed those two arms alone using the same capture and measure functions.

```bash
python -m benchmarks.compare_fused_situ_eden /tmp/situ-native.json \
  --backward --replays 8 \
  --plans docs/dense_situ_pingpong/candidate.json \
  --control-plans docs/dense_situ_pingpong/control.json
python -m pytest -q tests/test_situ_eden.py
```
