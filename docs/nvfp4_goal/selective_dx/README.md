# Does selective QK and O gradient packing transfer to dense models?

[Interactive results](index.html) · [Protocol and reproduction](protocol.md) · [Summary](summary.csv) · [Individual seeds](seeds.csv) · [Gradient norms](norms.csv) · [Validation timeline](checks.csv) · [Timings](groups.csv)

**The strongest result is D1024 with AdamW.** Selective packing beat standard NVFP4 on all three new seeds and MXFP8 on two. On D512 it made little difference to mean loss. Keep the current defaults. [Where gradient direction changes](../gradient_diagnosis.md) explains why removing a local source of error can leave the loss gap intact.

## What changed

For the Q, K and O input derivatives, compare two ways of packing each group of 16 incoming gradient values. Map the largest magnitude to 6 or 4 and choose the FP4 vector closer in direction. The selective policy leaves the dW packer and forward computation alone. The broad policy also changes V and includes dW. QKV shares an outer factor, so the selective policy can still change decoded V values. Both policies use NVFP4 products. The labels apply to the linears. The attention core stays in BF16 with RMS prenorm, QK RMSNorm and FP32 rotary tables.

We trained 64 bidirectional masked-byte trajectories on the two HOME RTX 5090s. The primary results use 48 trajectories with seeds 744–746. Each saw 12.288M positions over 1,500 updates. Seed 741 was a separate replication. The 12 previously measured control trajectories reproduced 18,000 training records, all five validation checkpoints and their previous final readouts exactly. The models and optimizers share training examples and masks within a seed.

## Loss at equal tokens

Mean loss in nats per masked byte on 315,392 held-out targets. The last three columns compare selective packing with standard NVFP4. Common Δ uses the same MXFP8 evaluator for both learned weight sets.

| Model | Optimizer | MXFP8 | NVFP4 | Broad | Selective | Δ | Wins | Common Δ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| D512 | AdamW | 0.49326 | 0.49746 | 0.50014 | 0.49708 | −0.00038 | 2/3 | −0.00030 |
| D512 | Muon | 0.44218 | 0.45801 | 0.45719 | 0.45726 | −0.00075 | 2/3 | −0.00074 |
| D1024 | AdamW | 0.44355 | 0.44804 | 0.44239 | 0.43561 | −0.01242 | 3/3 | −0.01241 |
| D1024 | Muon | 0.38638 | 0.39858 | 0.39571 | 0.39759 | −0.00099 | 2/3 | −0.00147 |

The per-seed changes below use the same sign convention. The previous window has 157,696 targets. The late checks average steps 1,128 and 1,500 on the original 19,712 targets. The last column uses the replication seed on the primary window.

| Model | Optimizer | 744 | 745 | 746 | Previous Δ | Late checks Δ | 741 Δ |
|---|---|---:|---:|---:|---:|---:|---:|
| D512 | AdamW | −0.00316 | −0.00548 | +0.00750 | −0.00010 | +0.00017 | −0.01333 |
| D512 | Muon | −0.00027 | −0.00449 | +0.00252 | −0.00126 | +0.00084 | −0.00043 |
| D1024 | AdamW | −0.01505 | −0.00568 | −0.01654 | −0.00956 | −0.01067 | −0.00521 |
| D1024 | Muon | −0.00422 | −0.00069 | +0.00193 | −0.00130 | −0.00060 | −0.00142 |

- **D1024 AdamW.** The mean improvement of 0.01242 against NVFP4 persisted under common MXFP8 evaluation. Mean accuracy increased by 0.375 percentage points to 86.79%. Compared with full MXFP8, the three loss changes were −0.01075, +0.00186 and −0.01491. The mean beat MXFP8 even after dropping any one seed. This is an exploratory result on one task.
- **D512 AdamW.** The replication seed alone suggested a 0.01333 gain. On the fresh seeds the gain fell to 0.00038, with paired standard deviation 0.00692. Seed 746 erased most of the benefit. The broad policy regressed on two of the three fresh seeds.
- **D512 Muon.** Selective packing recovered 4.7% of the 0.01583 mean gap to MXFP8. On the original checkpoint window the NVFP4 gap reached 0.06201 at step 384 and declined to 0.01363 at step 1,500. With selective packing the corresponding values were 0.06437 and 0.01173. The loss difference appeared early despite similar final gradient norms.
- **D1024 Muon.** The selective gain was 0.00099, or 8.1% of the gap. The broad policy gained 0.00287, or 23.5%, and improved all three seeds. Its wider coverage changes both V and dW. This comparison cannot separate their effects. Neither packing policy beat full MXFP8 on any of the six fresh Muon comparisons across both widths.

## Magnitude and cost

Norms are medians across seeds of each trajectory's median global pre-clip gradient norm over the final 250 steps. The two speed columns use paired whole-update timings, including the optimizer. The last column counts selective groups reaching 1.30× MXFP8.

| Model | Optimizer | MX norm | NV norm | Selective norm | Selective / MX | Selective / NV | ≥1.30× |
|---|---|---:|---:|---:|---:|---:|---:|
| D512 | AdamW | 1.019 | 1.005 | 1.003 | 1.2955× | 0.9998× | 0/12 |
| D512 | Muon | 3.469 | 3.414 | 3.423 | 1.2163× | 1.0016× | 0/12 |
| D1024 | AdamW | 0.651 | 0.663 | 0.657 | 1.4328× | 0.9999× | 12/12 |
| D1024 | Muon | 1.651 | 1.688 | 1.690 | 1.2585× | 1.0006× | 0/12 |

Global norms compare independently trained models. They cannot determine whether two gradients point in the same direction. In the [matched-state D512 study](../masked_dense/directions/gradients/trace/README.md), Muon amplified small directional changes in the late solve. In [E32](../masked_e32/periods/README.md), the short-lived V excess came from the O input derivative and largely preceded the period of highest Muon loss sensitivity.

The selective path adds no launches. The small throughput differences from native NVFP4 do not establish a speed advantage. Setup allocation comes from the initial capture on seed 741. Fresh seeds reuse the graphs after restoring model, optimizer and random state. See the [protocol](protocol.md) for the controls and limits.
