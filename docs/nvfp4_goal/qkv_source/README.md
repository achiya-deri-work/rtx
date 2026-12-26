# Where does QKV lose accuracy under Muon?

The [forward study](../forward_scope/README.md) identified QKV as a promising place to improve convergence. Two complete factorial studies now isolate which part of that forward is sensitive. A subsequent six-seed training test uses the actual NVFP4 kernels throughout.

**V showed the clearest effect.** Both X and W quantization mattered. Adding four nearby scale candidates reduced single-layer QKV error by 6.6% relative to standard 4/6. In training the mean loss reduction was small, accuracy was mixed, and throughput fell by 0.44%. Keep the original policy as the default.

## What was held constant

All runs use the 32,067,840 parameter dense causal decoder with six layers, D768, 12 heads, SiTU H1280, RMS prenorm, QK norm, RoPE, no sink, BF16 attention and the [matched Muon recipe](../matrix/README.md#controls). Only QKV changes in each block. O and SiTU both use NVFP4 in both passes. Each run gets 600 updates of 16 × 512 byte targets and the same disjoint 131,072-target evaluation. Native evaluation follows the training forward policy. Common evaluation uses BF16 to read the learned weights. The audit checks the source fingerprint, optimizer settings, ordered data, initial weights, initial common evaluation, step counts and finite metrics. All trials ran on HOME 5090s and Torch 2.15.0+cu132.

The diagnostic [training driver](../../../benchmarks/eden_qkv_source.py) replaces only the forward value. Its backward sends the incoming gradient to the original NVFP4 operation with its original saved operands. For fixed inputs and upstream gradient the compiled layer checks matched dX, dW and the generator state exactly. Full model gradients and subsequent states can differ. The extra operations serve diagnosis only. Each study has its own control. The JSON field `qkv_forward` overrides the base `fixed` policy.

## Activation vs weight quantization

[12 endpoints](operands_endpoints.csv) · [Per-seed effects](operands_effects.csv)

GPU 0, seeds 711–713. Decode the actual packed E2M1 values and E4M3 scales with the original outer factors. Keep the same BF16 linear for every cell. Its two decoded operands can be represented exactly in BF16. The product can differ from NVFP4 tensor core accumulation. The 512-row device test matched the native output exactly. The two studies also had identical initial native readouts for their control seeds, though final values differed.

| Restored to BF16 | Native loss | Accuracy % | Common loss | Common accuracy % |
|---|---:|---:|---:|---:|
| Neither | 0.94086 | 71.279 | 0.93588 | 71.421 |
| X | 0.93570 | 71.365 | 0.93167 | 71.513 |
| W | 0.93610 | 71.435 | 0.93041 | 71.626 |
| X and W | 0.93096 | 71.613 | 0.92646 | 71.739 |

Average each intervention's marginal change across both switch orders for each seed. X and W recovered 0.00515 and 0.00475 of native loss, respectively, or 52% and 48% of the joint reduction. Common BF16 evaluation gives 0.00408 and 0.00534. Both effects reduced loss on every seed. The similarity of the mean effects supports testing both operands.

## Q vs K vs V

[24 endpoints](roles_endpoints.csv) · [Per-seed effects](roles_effects.csv)

GPU 1, seeds 711–713. Compute the native NVFP4 projection and replace selected output slices with the corresponding results from a BF16 projection of the original inputs and weights. The switch is before QK normalization, RoPE and attention.

| BF16 output slices | Native loss | Accuracy % | Common loss | Common accuracy % |
|---|---:|---:|---:|---:|
| None | 0.93859 | 71.368 | 0.93293 | 71.515 |
| Q | 0.93887 | 71.358 | 0.93466 | 71.475 |
| K | 0.93818 | 71.389 | 0.93347 | 71.478 |
| V | 0.93581 | 71.385 | 0.92891 | 71.606 |
| QK | 0.93654 | 71.372 | 0.93330 | 71.505 |
| QV | 0.93739 | 71.388 | 0.93157 | 71.533 |
| KV | 0.93269 | 71.435 | 0.92779 | 71.609 |
| QKV | 0.93357 | 71.526 | 0.92943 | 71.631 |

The [report](../../../benchmarks/report_eden_qkv.py) averages the marginal changes over all six possible orders of switching the slices. Negative changes improve loss. The three effects sum to the difference between switching all slices and none.

| Metric | Q | K | V | Joint |
|---|---:|---:|---:|---:|
| Native loss | +0.00038 | −0.00232 | −0.00308 | −0.00502 |
| Common loss | +0.00154 | −0.00095 | −0.00409 | −0.00350 |
| Native accuracy, pp | +0.025 | +0.064 | +0.070 | +0.158 |
| Common accuracy, pp | −0.014 | +0.025 | +0.104 | +0.116 |

V improved loss and accuracy in both readouts on all three seeds after averaging orders. K lowered native loss in all three. Q lowered native loss on one seed. A small positive effect on loss for Q is not evidence that its noise benefits training. The comparison uses one architecture and QK norm throughout. It cannot establish whether QK norm explains V's sensitivity.

## Testing neighboring block scales

[CuTe experiment](../../../benchmarks/eden_neighbor.py) · [All training projection timings](neighbors_timing.csv) · [Per-seed training results](neighbors_matched.csv)

For each group of 16 values, keep the rounded E4M3 scales from peak/6 and peak/4. Three choices add the next lower code for peak/6. Six choices add one lower and one higher code around both. Clamp to the normal positive scale range. Re-encode the values and keep the lowest squared reconstruction error, preserving the original choice on ties. Outlier clipping is still possible. The saved operands change too, so the new training runs use the candidate for forward and backward. This design retains the original tensor core products, stochastic gradient quantization and packed storage.

The GPU 0 screen holds the original four-way QKV winning schedules fixed at 8192 × 768 → 2304. A is full MXFP8 and B is the listed NVFP4 variant. Each of 16 observations per arm averages 12 complete graph replays, with four seconds between ABBABAAB, BAABABBA, BAABABBA and ABBABAAB. The [raw data](neighbors.json) include all groups, FP32 comparisons and configurations.

| Scale choices | Output relative L2 | dX | dW | Forward | Backward |
|---|---:|---:|---:|---:|---:|
| Original 4/6 | 0.12304 | 0.15649 | 0.15654 | 1.520× | 1.242× |
| W only, 3 | 0.12043 | 0.15420 | 0.15654 | 1.497× | 1.245× |
| W only, 6 | 0.11900 | 0.15323 | 0.15654 | 1.484× | 1.242× |
| Both, 3 | 0.11801 | 0.15420 | 0.15402 | 1.503× | 1.243× |
| Both, 6 | 0.11493 | 0.15323 | 0.15324 | 1.413× | 1.238× |

Every row passed all four groups in each direction. The lowest-error qualifying policy was six choices on both operands. On six paired seeds 711–716 with alternating run order, its mean native loss moved from 0.94029 to 0.93935. Common loss moved from 0.93540 to 0.93362. Both losses improved on five seeds. Native accuracy rose from 71.306% to 71.323% on average but fell on four seeds. The paired mean change was +0.016 percentage points with a sample standard deviation of 0.123. Mean steady throughput including Muon fell from 556.2k to 553.8k tokens/s. Peak steady allocations averaged 1.63 GiB in both cases. The synthetic error reduction alone overstates the case for adoption.

## Reproduction

The runs predate the H256 panel changes. The previous source fingerprint is `740fc7974d3322e6baa872fb3287037142dba35a8dfad6125f0ac8b8bb20f131`. Rebuild that source in a separate temporary copy for the original audit. The [reverse patch](../before_row_panels.patch) applies only inside that copy. New runs using the current source have their own fingerprint.

```bash
root=$PWD
audit=$(mktemp -d)
cp -r benchmarks rtx "$audit/"
(
  cd "$audit"
  git apply --no-index "$root/docs/nvfp4_goal/before_row_panels.patch"
  export PYTHONPATH="$PWD"
  for study in operands roles; do
    python -m benchmarks.report_eden_qkv "$root/docs/nvfp4_goal/qkv_source" "$study"
  done
  python -m benchmarks.report_eden_neighbor "$root/docs/nvfp4_goal/qkv_source"
)
```

For new training use a fresh directory on one available GPU per study. Each cohort must keep its controls on the same device. The speed screen must finish before training the selected scale policy.

```bash
out=$(mktemp -d)
for arm in decoded xw w x; do
    python -m benchmarks.eden_qkv_source "$out" "$arm"
done
python -m benchmarks.report_eden_qkv "$out" operands
for arm in native qkv q k v kv qv qk; do
    python -m benchmarks.eden_qkv_source "$out" "$arm"
done
python -m benchmarks.report_eden_qkv "$out" roles
python -m benchmarks.compare_eden_neighbor "$out/neighbors.json"
python -m benchmarks.train_eden_neighbor "$out/training" "$out/neighbors.json"
python -m benchmarks.report_eden_neighbor "$out"
```
