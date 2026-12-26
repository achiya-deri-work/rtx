# Relative step sizes in routed Muon

[Compare four settings](index.html) · [Protocol](protocol.md) · [Paired results](summary.csv) · [Checkpoints](scores.csv) · [Measured updates](steps.csv) · [Clipping](clipping.csv)

**Keep the same LR on routed gate, up and down after independent RMS normalization.** Equalizing the initial percentage steps raised late loss and lowered accuracy on all 12 paired comparisons. Both comparisons at matched total update energy favored keeping the larger relative step for down.

## Learning

Each cell shows mean native validation loss in nats per byte. Average steps 800, 900 and 1,000 for each seed before averaging the three seeds. The last column subtracts MXFP8 from NVFP4.

| Tokens | Setting | NVFP4 | MXFP8 | Gap |
|---:|---|---:|---:|---:|
| 4,096 | Exact | **0.97992** | **0.97080** | 0.00912 |
| 4,096 | Relative | 0.99917 | 0.99299 | 0.00618 |
| 4,096 | Reduced | 0.99085 | 0.98252 | 0.00833 |
| 4,096 | Down only | 1.00857 | 1.00312 | 0.00545 |
| 8,192 | Exact | **0.91120** | **0.90175** | 0.00945 |
| 8,192 | Relative | 0.93267 | 0.92430 | 0.00837 |
| 8,192 | Reduced | 0.92420 | 0.91589 | 0.00832 |
| 8,192 | Down only | 0.94468 | 0.93726 | 0.00742 |

At 8K, redistributing the same total update from down to gate/up raised NVFP4 loss by 0.02147 ± 0.00266 and MXFP8 loss by 0.02256 ± 0.00170. The spreads are sample standard deviations of paired changes. Accuracy fell 0.699 and 0.625 percentage points respectively. The change in the loss gap was −0.00108 ± 0.00390 and only one seed showed a smaller gap. At the final checkpoint the mean gap actually grew from 0.00837 to 0.00958.

The second equal-energy comparison, down only against reduced, raised late 8K loss by 0.02048 for NVFP4 and 0.02138 for MXFP8. Lowering down alone while holding gate/up fixed cost 0.03349 and 0.03552 against exact. None met the criterion for a longer run.

Common BF16 evaluation gave nearly the same 8K relative-versus-exact penalties of 0.02145 and 0.02248. The differences therefore persist when the trained models use the same evaluation arithmetic. After step 100, none of the routed blocks clipped under any rule. Clipping in the separate AdamW group rose from 7.30% to 10.59% of steps on NVFP4 and from 5.30% to 8.52% on MXFP8. This observation does not establish the cause of the loss increase.

## What the comparison isolates

In this six-layer decoder, the gate and up matrices start at about 0.01759 weight RMS. The residual down matrix starts at about 0.00508 because the initializer divides its standard deviation by √12. The [exact update](../exact/README.md) has RMS 0.2 × 0.0003 = 0.00006 after the learning rate and before decay. That moves down about 1.18% of its initial weight RMS and gate and up about 0.34%.

All four settings use the same per-matrix normalization to 0.2. Two change the relative learning rates to equalize the initial percentage steps. Since gate, up and down have the same number of entries, the total RMS factor is √((2g² + d²)/3) for gate/up LR multiplier g and down multiplier d. This gives two comparisons at matched total update energy. Both use fixed factors throughout training. Decoupled decay stays fixed.

| Setting | Gate and up LR | Down LR | Aggregate update RMS | Initial gate and up step | Initial down step |
|---|---:|---:|---:|---:|---:|
| Exact | 0.000300 | 0.000300 | 0.000060 | 0.341% | 1.181% |
| Relative | 0.000360 | 0.000104 | 0.000060 | 0.409% | 0.409% |
| Reduced | 0.000250 | 0.000250 | 0.000050 | 0.284% | 0.984% |
| Down only | 0.000300 | 0.000087 | 0.000050 | 0.341% | 0.341% |

## Controls

The 49.1M model uses D512, six blocks, 32 routed H128 SiTU experts per block, top four, shared H512 SiTU, prenorm, QK normalization and FP32 RoPE tables. Only the routed projections switch precision in both directions. Only those weights use Muon. The shared expert and attention projections use MXFP8 and the attention core uses BF16. AdamW updates all other parameters.

Each run uses the same TinyStories byte stream and initialization as its paired control. The 4K and 8K pools consume 4.096M and 8.192M training targets respectively. Their held-out pools use the last 65,536 and 131,072 targets with separate next-token windows. The data overlap across pool sizes. The three seeds are the replication units within each pool.

The [fused CuTe optimizer](../cute/README.md) binds separate device LR buffers for gate/up and down at capture. The experiment updates these scalar values between runs, keeping the production code, routing algorithm and selected kernel schedules fixed. Learned routes can change as soon as the parameters diverge. Each card first replays 100 updates for both unchanged controls on seed 731 and checks full training records, validation values, state, gradient, route and RNG digests. Every new arm must match the seed-specific initial state, first pre-update record, byte hashes and checkpoint RNG sequence. The five update probes subtract the decay contribution from the change in each FP32 master.

Across 36 new runs, all 103,680 measured matrix changes were within 1.9 × 10⁻¹⁰ of their respective targets. The [direction probe](../alignment/README.md) examines what remains after matching absolute RMS. These short runs isolate E32 routed weights. They do not establish an optimal LR or the best allocation on another model.

## Reproduction

Use the same environment as the [parent study](../exact/README.md). The two GPU commands may run concurrently. Choose an unused directory. Omitting the directory for the last two commands reads the archived data.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.train_situ_muon_relative "$out" --tokens 4096
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.train_situ_muon_relative "$out" --tokens 8192
python -P -m benchmarks.report_situ_muon_relative "$out" --verify-data
python -P -m benchmarks.plot_situ_muon_relative "$out"
```
