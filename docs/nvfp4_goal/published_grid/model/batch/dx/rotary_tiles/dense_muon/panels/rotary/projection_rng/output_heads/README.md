# Should Muon split attention O by head?

**Keep QKV split by head and O whole for E128.** Splitting O raised late loss and lowered accuracy for MXFP8 and NVFP4 on all three seeds. Fewer steps were clipped. The apparent reduction in the precision gap came from a larger quality regression on MXFP8.

[Protocol](protocol.md) · [Step readings](points.csv) · [Per-seed changes](effects.csv) · [Interaction intervals](interaction.csv) · [Quality limits](summary.csv) · [GPU times and memory](performance.csv)

## Equal data

The table averages steps 2,600 through 3,000 in increments of 100 within each seed, then averages the three seeds. Each arm trains on 98,304,000 targets through step 3,000. Native scores use each arm's training precision. The common BF16 readout also recomputes routing in FP32. Clipping is measured over updates 101 to 3,000.

| Precision | O update | Native loss | Native accuracy | BF16 loss | Clipped steps |
|---|---|---:|---:|---:|---:|
| MXFP8 | Whole | 0.57671 | 81.560% | 0.57631 | 14.89% |
| MXFP8 | Per head | 0.58065 | 81.446% | 0.58028 | 11.38% |
| NVFP4 | Whole | 0.58498 | 81.322% | 0.58185 | 12.97% |
| NVFP4 | Per head | 0.58808 | 81.219% | 0.58501 | 10.68% |

Native loss rose by 0.00310 on NVFP4 and 0.00394 on MXFP8. The gap went from 0.00827 to 0.00742. Its mean change was −0.00084 with an exploratory paired 95% interval of [−0.00657, +0.00488]. The common BF16 gap changed by −0.00081. The original and split schedules both missed the joint step-3,000 limits. For the split, loss passed with a one-sided upper bound of 0.00949 against 0.00966. Accuracy failed with a lower bound of −0.379 percentage points against −0.294.

## Equal GPU time

NVFP4 had lower loss and higher accuracy than its matching MXFP8 arm in [all 15 late comparisons](late.csv) under each optimizer layout, in both readouts. Under whole O the mean native NVFP4 advantage was 0.01416 loss and 0.448 percentage points accuracy. Under per-head O the advantage was 0.01512 loss and 0.445 points. Each schedule uses its own measured MXFP8 time budgets. The largest timing mismatch was 0.022%. Only the within-schedule precision comparison matches GPU time.

The warm NVFP4/MXFP8 throughput ratio averaged 1.309× with whole O and 1.308× with split O. Split O took 88.18 s for 2,900 measured NVFP4 updates and 115.36 s for MXFP8. Training peak allocation averaged 4,073 and 4,452 MiB respectively, including resident data and evaluation parameters. Fresh seed 712 controls had similar peaks. The archived whole-O NVFP4 runs used about 450 MiB less than the fresh whole-O run, so avoid attributing that difference to the split. The sequential runs include GPU training and optimizer work after warmup. They exclude compilation, evaluation and host logging. Small timing differences need an interleaved benchmark.

## What changed

Q, K and V already had independent 64 × 768 Muon matrices for each head. We changed O from one 768 × 768 matrix to twelve 768 × 64 matrices in each of four blocks. O consumes the concatenated heads along its input columns. The new solver uses strided column views, computes one Frobenius norm and five Newton–Schulz iterations per head, then writes the final updates back in the original layout. The original dense solver still updates QKV, gate/up and down. Expert and AdamW updates are unchanged.

The Gram reduction order matters at BF16 precision. On these shapes a single batched Gram product changed some entries compared with independent Torch products, even with reduced-precision reductions disabled. The experimental path computes individual Gram matrices and batches the polynomial and update products. The [tests](../../../../../../../../../../../../tests/test_situ_output_heads.py) compare FP32 momentum, FP32 master and BF16 visible weights against independent Torch Muon matrices at D768 and D1024, including changed-input CUDA Graph replay and a zero-gradient head. Use the trainer's full-precision BF16 reduction setting. This parity test covers selected inputs. Both boundary choices retain Nesterov momentum 0.95, clipping at one and AdamW RMS matching. The maximum matrix dimension stays 768 so the learning rate multiplier is unchanged.

The workload is the four-block 165.6M E128 model on 64 sequences of 512 byte targets per update. Both arms use BF16 causal attention, RMS prenorm, QK normalization and FP32 rotary. The projection and SiTU linears change precision together in forward and backward. We use the original stochastic rounding schedule and the original live weights at every evaluation. There is no checkpoint averaging.

## Reproduce

Use the original HOME [training environment](../README.md) and corpus. GPU 1 runs the split candidates for seeds 711 and 713 against its archived whole-O runs. GPU 0 repeats both whole-O controls and both split arms for seed 712. In each pair, initial weights, data order, evaluation, GPU and the first training triplet must match. The second triplet must differ after the O update. Replaying seed 712 checks the original training histories over every shared step and both fixed-data validation formats. For that seed the report also checks the step-3,000 RNG state within precision. Seeds 711 and 713 have no matching archived RNG digest.

```sh
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_situ_output_heads 0 --out "$out" &
first=$!
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.train_situ_output_heads 1 --out "$out" &
second=$!
wait "$first" && wait "$second" && python -m benchmarks.report_situ_output_heads "$out"
```

To rebuild the tables from the archived runs, execute `python -m benchmarks.report_situ_output_heads` from the repository root.

