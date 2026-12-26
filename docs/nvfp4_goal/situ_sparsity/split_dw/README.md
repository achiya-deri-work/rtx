# Parallel weight gradients for dense and shared H512 SiTU

**Splitting the token reduction improved full backward in 24/24 timing groups.** This removes much of the [gap to routed SiTU](../README.md) at D768. At D512 the measured gains still leave backward below 1.35× MXFP8. The earlier accepted exception for dense H256 at 2K does not cover these H512 cases.

## Compiled SiTU training

The control is the previous [64×64 shared schedule](../../masked_e32/jointdw1.json) transferred to each shape. Only the two dW schedules change. The last three columns use full MXFP8 with saved gate/up, a packed gated product and its own backward as the reference. Every measurement includes the final reduction. Compare times within this study. Prior studies used different input distributions and schedules.

| D | Tokens | Down / gate-up tiles and splits | B µs before → after | B gain | F / MX | B / MX | F+B / MX |
|---:|---:|---|---:|---:|---:|---:|---:|
| 512 | 8K | 64×128 / 4, 64×128 / 2 | 102.6 → 96.7 | 1.060× | 1.301× | 1.219× | 1.248× |
| 512 | 16K | 128×128 / 8, 128×128 / 4 | 182.7 → 166.2 | 1.099× | 1.403× | 1.325× | 1.351× |
| 512 | 32K | 128×128 / 8, 128×128 / 4 | 375.2 → 334.3 | 1.122× | 1.534× | 1.336× | 1.395× |
| 768 | 8K | 64×128 / 2, 64×128 unsplit | 123.1 → 110.0 | 1.118× | 1.342× | 1.524× | 1.462× |
| 768 | 16K | 64×128 / 2, 128×128 / 2 | 225.4 → 197.6 | 1.142× | 1.464× | 1.507× | 1.492× |
| 768 | 32K | 128×128 / 4, 128×128 / 2 | 477.1 → 413.1 | 1.155× | 1.540× | 1.511× | 1.520× |

The 8K D768 gate/up winner was unsplit. The 32K D768 gate/up improvement over the best unsplit tile was 1.13× in isolation, much smaller than the 2.00× over 64×64. Wider tiles alone address part of the issue. The timings support grid underfill as a contributor. They do not quantify occupancy or bandwidth with performance counters.

## E32 at 32K

Six D512 blocks, H512 shared expert, four of 32 H128 routed experts, per-sample Sinkhorn, pooled QB and repair, RMSNorm, QK RMSNorm and bidirectional BF16 attention. The two controls reproduced [all 524 updates](../../masked_e32/stack/README.md) exactly. Every comparison uses seed 741. Only the shared expert dW changes between the NVFP4 arms.

| Optimizer | MXFP8 ms | NVFP4 ms | Split NVFP4 ms | Gain vs NVFP4 | Speed vs MXFP8 | NVFP4 loss before → after |
|---|---:|---:|---:|---:|---:|---:|
| AdamW | 34.499 | 29.158 | 28.805 | 1.013× | 1.198× | 0.52407 → 0.52871 |
| Muon + AdamW | 35.552 | 30.454 | 30.375 | 1.004× | 1.172× | 0.52334 → 0.52059 |

All eight paired groups favored split-K. The Muon gain is marginal. Backward saved 0.256 and 0.241 ms per update. Neither model reached 1.30×. Incremental setup peaks were within 2 MiB of the same precision controls in these multi-arm processes. This does not establish standalone peak memory.

The RNG matched at each check. Both optimizers started with identical loss and accuracy. The first gradient norm changed from 8.4933071 to 8.4933081 and later optimizer states differed. At update 524, accuracy changed from 84.41% to 84.21% for AdamW and from 84.24% to 84.35% for Muon. A single seed with changes in both directions cannot establish convergence parity.

[Layer times, scratch and minimum group ratios](layers.csv) · [Whole updates](updates.csv) · [Group ratios](speed.csv)

## Using the experimental path

Pass `allow_split_k=True` to `rtx.autotune.situ_eden.tune_situ_eden` or the `EdenSiTU` constructor before calling `autotune_`. For `BalancedMoE` with the NVFP4 SiTU backend and shared experts, call `autotune_(x, allow_shared_split_k=True)` in training. These are opt-in switches. The search considers the two dW choices independently and includes unsplit alternatives. An enabled search uses a distinct cache identity. The quick opening is a prior from these measurements. The archived timings use explicitly selected plans, so they do not measure first-hit tuner quality.

The direct schedule fields are `down_dw_tile` and `gu_dw_tile`. Each accepts a tile (64×64, 64×128 or 128×128) and a suffix such as `128x128_split8`. A split requires the token count divisible by 128 times the number of parts. Each partial is FP32 and scratch costs 4 × parts × output rows × output columns bytes for that product. At D512 and 32K this is 8 MiB for each dW. The two scratch allocations can have disjoint lifetimes.

### Operand and lifetime maps

- For output tile (i,j) and split z the producer reads the original A and B at K128 tile z × tiles_per_split + local_tile. Quantized bytes use row stride K/2. The two native scale grids retain their full row strides and use the same K128 tile number. A 64-row half tile selects its own half of the native scale block.
- Producer TMA → full barrier → MMA consumers → existing empty barrier → next TMA stage. The fragment's identity coordinates select unique (row,column) pairs in each partial plane. Stores write two adjacent FP32 columns to (z × M + row) × N + column. The next kernel on the same stream reads four adjacent values from each plane in ascending z, multiplies the reduced result by the two outer factors and rounds once to BF16. No atomic summation or shared output aliasing is required.

## Reproduction

Use the [paired environment](../../masked_e32/per_sample/protocol.md). Use fresh output paths on each HOME 5090. Set `i=0` for D512 and AdamW, `i=1` for D768 and Muon plus AdamW. Both complete model runs use D512.

```bash
export CUDA_VISIBLE_DEVICES=$i PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
out=$(mktemp -d)
python -P -m benchmarks.screen_situ_split_dw "$((512+256*i))" "$out/splitrun$i.json"
python -P -m benchmarks.compare_situ_split_dw "$out/splitrun$i.json" "$out/splitwhole$i.json"
flags=()
if [ "$i" = 1 ]; then flags+=(--grouped); fi
python -P -m benchmarks.compare_masked_e32_updates "$i" "$out/skstack32768_$i.json" --tokens 32768 --split "${flags[@]}"
python -P -m benchmarks.report_situ_split_dw
```

The last command verifies the repository records and regenerates the CSV files. The screen uses full packed products with fresh outputs, 12 split and three unsplit plans, eight timed samples of 24 replays per candidate. The selected tiles face new data in full compiled forward/backward graphs. Each pair follows ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps, complemented on GPU 1. Each sample includes 12 forward/backward replays or 32 consecutive optimizer updates. Absolute times are medians. Speed uses the reciprocal of the median group latency ratio.

The independent FP32 oracle screens all outputs and gradients. Over three additional replay seeds with fresh inputs including zero rows, output, dX and RNG matched the prior schedule exactly. Maximum dW relative L2 change was 0.00359%. These checks cover sampled inputs. Reassociating FP32 accumulation can affect rounding. See [the kernel tests](../../../../tests/test_situ_split_dw.py).
