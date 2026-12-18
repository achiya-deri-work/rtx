# Saving MXFP8 gated products in BalancedMoE

18 December 2026 · RTX 5090 · Torch 2.14.1+cu132 · CuTe DSL 4.7.0 ·
[Layer API](../balanced_moe.md#saved-gated-products) · [Raw timing and gradient records](saved_moe.json.gz)

For a packed image encoder with 16 experts, saving just the gated
products in both routed and shared experts improved full-layer training
throughput by 4.5% after independent tuning. At a common fixed schedule
the improvement was 1.6%. Saving the products increases live memory at
the end of forward. Whether it reduces peak memory depends on the
backward workspace. Keep recomputation as the default.

## Whole-layer measurements

Each step covers the router, routed and shared experts, combination and
all first-order gradients through the input and parameters. It excludes
the optimizer. Both arms start with identical parameters, nonzero router
projections, inputs, packed offsets and upstream gradients. Inputs are
synthetic. Each layer uses one shared expert and 16,384 tokens.

| Pack and schedule | Recompute ms | Saved ms | Paired speedup | Forward live MiB A → B | Training peak MiB A → B |
|---|---:|---:|---:|---:|---:|
| Images, independently tuned | 2.769 | 2.648 | 1.045× | 68.7 → 82.1 | 413.3 → 404.6 |
| Images, fixed | 3.865 | 3.802 | 1.016× | 70.0 → 84.3 | 414.6 → 406.5 |
| Text, fixed | 4.743 | 4.658 | 1.018× | 92.8 → 110.2 | 442.2 → 452.4 |

- Images use 16 sequences of 256–2,304 tokens, width 512, top-4 routing,
  routed hidden width 128 and shared width 256. Capacity is 4,576 per
  expert. The MXFP8 product and scales occupy 9.22 MiB across routed
  experts plus 4.125 MiB for the shared expert.
- Text uses eight sequences of 512–4,096 tokens, width 768, top-2 routing,
  routed hidden width 256 and shared width 512. Capacity is 2,272 per expert.
- A uses recomputation and B uses `backward_state="mxfp8"`. The tuned
  comparison uses independent quick budgets of eight trials per component
  and disables the BF16 dW challenger in both arms. All eight routed trials
  in each arm passed the operational oracle. The fixed pairs share the
  same joint expert schedule and prequantized shared projections. The
  implementation of the derivative epilogue depends on the storage choice.
- Each pair used compiled fullgraph execution under external CUDA graph
  replay. The groups were `ABBABAAB`, `BAABABBA`, `BAABABBA`, `ABBABAAB`,
  with four seconds between groups. The table reports pooled medians
  over 16 measurements per arm. Speedup is the reciprocal median of the
  four within-group B/A median-time ratios. Clocks were uncontrolled.
  Memory counts incremental allocated bytes above a warmed layer in
  separate compiled calls. Live allocations also include routing state,
  output and allocator rounding. A stack can keep products from multiple
  layers live at once.

Output and all 56 input and parameter gradients agreed exactly in each
comparison. These measurements cover one training step at fixed weights.
They do not establish convergence, optimizer speed or a universal advantage.

## How it works

The prepared forward already produces a feature-scaled E4M3 gated product.
Only that tensor and its E8M0 scales become extra routed autograd state.
The down projection runs again for route-weight gradients. The separate
backward skips the gate/up GEMM that used to regenerate the product.
Joint backward already needed only one gate/up GEMM. Its derivative
epilogue can now dedicate all warps to dP, the gradient of the gate and
up projections. It emits both orientations of dP without computing or
storing another gated product. Down dW preparation reuses the dense MLP
decoder and changes from feature blocks to blocks of 32 tokens independently
inside each expert. The product stays read-only across all consumers.

The comparison with recompute leaves the routing policy, gradient formulas
and BF16 model boundaries unchanged. The much larger `saved_mx` and
`saved_bf16_dw` options remain available under `allow_saved_moe=True`.

## Reproduction

Use a fresh process with one visible SM120 GPU for each comparison.

```bash
python -m benchmarks.bench_moe_saved_product --output images.json
python -m benchmarks.bench_moe_saved_product --trials 0 --output fixed.json
python -m benchmarks.bench_moe_saved_product --trials 0 --pack text --width 768 \
    --hidden 256 --shared 512 --top-k 2 --output wide.json
```

## Gate and up storage

[Raw controls and timings](saved_moe_options.json.gz) · [Constructor options](../balanced_moe.md#choosing-how-much-to-keep)

The same packed image workload above used the native sharded router and
`split_warp` repair on both sides of each storage comparison. Shared
experts saved MXFP8 products in B. A recomputed all experts. The fixed
expert schedules, pairing order and measurement procedure match the
fixed experiment above. Runs used two RTX 5090s. Compare each B with
its own paired A because clocks and device speeds differ.

| B routed state | Save down output | A ms | B ms | A/B | B live MiB | B peak MiB | dX change | Max gate/up dW change |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| MXFP8 product | No | 2.447 | 2.390 | 1.025× | 83.1 | 405.2 | 0 | 0 |
| MXFP8 product | Yes | 2.478 | 2.414 | 1.029× | 155.0 | 472.2 | 0.0004% | 0 |
| MXFP8 gate/up | No | 2.403 | 2.328 | 1.030× | 101.5 | 384.7 | 1.57% | 4.76% |
| MXFP8 gate/up | Yes | 2.373 | 2.288 | 1.037× | 173.5 | 453.6 | 1.57% | 4.76% |
| BF16 gate/up | No | 2.478 | 2.367 | 1.047× | 118.8 | 402.0 | 0.45% | 1.24% |
| BF16 gate/up | Yes | 2.494 | 2.349 | 1.056× | 191.1 | 471.2 | 0.45% | 1.24% |

A used 68.8 MiB live after forward and peaked at 413.9 MiB.
Gradient change is the L2 norm of B minus A divided by the L2 norm
of A, measured separately for each tensor. The last column reports
the largest ratio across routed gate and up parameters. All outputs
matched exactly. Saving down outputs changed the router projection
gradient by 0.0066% with the alternate reduction order. The saved
gate/up modes keep the forward product for down dW, so rounding the
preactivations affects only the derivative path.

At the fixed schedule, BF16 preactivations save more time than the MXFP8
version and introduce a smaller gradient difference. The MXFP8 version
has the smallest measured peak. Saving down outputs costs 71.5 MiB of
routed payload per layer. The timing gain over the corresponding mode
without down outputs was small relative to that cost.

On the text pack, the fixed native sharded router and top-2 routing
gave 3.194 → 3.029 ms (1.055×) with BF16 gate/up. Live allocations
increased from 92.1 to 145.6 MiB. Peak allocations were 441.5 and
441.9 MiB. The output matched exactly. Input and maximum gate/up
gradient changes were 0.58% and 1.27%.

A separate router pair kept product storage fixed. Switching from
`mixed` to `split_warp` repair improved the full step from 2.643 to
2.421 ms (1.090×). It matched every output and gradient exactly.
This is a combined change to repair staging and short-row selection.
That run used 16 experts and top-4. The [router tuner](../balanced_router.md#assignment-and-repair-selection)
now admits the schedule across the packed domain.

```bash
python -m benchmarks.bench_moe_saved_product --trials 0 --router native --pack text --width 768 \
    --hidden 256 --shared 512 --top-k 2 --state gate_up_bf16 --output text_bf16.json
python -m benchmarks.bench_moe_saved_product --trials 0 --router compare --output router.json
python -m benchmarks.bench_moe_saved_product --trials 0 --router warp --state gate_up_bf16 --output bf16.json
python -m benchmarks.bench_moe_saved_product --trials 0 --router warp --state gate_up_mxfp8 --save-expert-output --output mx_out.json
```

With `--router warp --trials 8`, both arms tune their routed experts
independently and keep the same router and shared schedules. With
`--trials 8` and no router override, each arm tunes all three components.

### Routing and empty sequence slots

The same 16 images contain 16,384 tokens. With 36 experts and top-6,
there are 98,304 real assignments in either run. Appending 48 copies of
the final offset creates 48 empty sequences. The compiled layer reserves
space for any future partition of those tokens into up to 64 sequences.
Each sequence gets separate 32-row aligned storage per expert. This raises
the per-expert capacity from 3,232 to 4,768 rows.

| Saved routed state | Sequence slots | Mixed ms | Split warp ms | Paired speedup | Split warp forward live MiB | Split warp peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| Product | 16 | 3.461 | 3.111 | 1.110× | 102.6 | 580.0 |
| Product, gate and up in MXFP8 | 16 | 3.421 | 3.080 | 1.111× | 132.0 | 552.5 |
| Product, gate and up in MXFP8 | 64 | 4.297 | 3.950 | 1.087× | 153.8 | 735.2 |

These are complete compiled layer forward and backward measurements on
one RTX 5090 with Torch 2.14.1, width 512, routed hidden width 128 and
shared width 256. Both arms use fixed matched schedules and shared MXFP8
product storage. Only the packed repair backend differs within a pair.
The output and all 116 gradients matched exactly for each pair. Each
row used four interleaved groups and four-second gaps. The two slot counts
were separate runs. Peak memory is incremental for one layer. Layers
can reuse temporary workspace, so multiplying this peak by depth would
overstate the stack cost. [Raw records](routing_e36.json.gz)

```bash
for slots in 16 64; do
    python -m benchmarks.bench_moe_saved_product --trials 0 --router compare \
        --experts 36 --top-k 6 --state gate_up_mxfp8 --sequence-slots "$slots" \
        --output "router_e36_${slots}.json"
done
```

### Equal expert tuning budgets

The same image pack ran with eight routed trials available per arm.
Both arms used the same `split_warp` router, prequantized shared expert
schedule and MXFP8 weight gradients. B stored the shared MXFP8 product.
The measurements cover the entire compiled layer. Each row has its own
paired baseline.

| B routed state | A ms | B ms | Paired A/B | B live MiB | B peak MiB |
|---|---:|---:|---:|---:|---:|
| BF16 gate/up | 2.046 | 1.968 | 1.041× | 117.9 | 401.5 |
| MXFP8 gate/up | 2.011 | 1.925 | 1.043× | 101.2 | 384.2 |

Both A runs held 68.8 MiB and peaked at 413.9 MiB. The gradient
differences match the fixed pairs above. These measurements support
similar throughput. Choose BF16 gate/up for smaller gradient changes
or MXFP8 gate/up to reduce retained storage. Product-only storage
preserves the original derivative inputs.

```bash
python -m benchmarks.bench_moe_saved_product --trials 8 --router warp --state gate_up_bf16 --output tuned_bf16.json
python -m benchmarks.bench_moe_saved_product --trials 8 --router warp --state gate_up_mxfp8 --output tuned_mx.json
```

### Full tuning and graph lifecycle

The benchmark completes all tuning for both arms before capturing
either graph. It keeps both compiled callables alive until timing ends.
An earlier run that tuned the second arm after capturing the first
encountered CUDA error 719 during paired warmup. A separate check
replayed both graphs after cache eviction without reproducing the failure.
Its cause remains unresolved. Two other all-component runs stopped at
the shared MLP timing stability gate. No timings from those attempts
are included. The paired expert controls above avoid tuning the shared
MLP and router and keep those schedules matched.

With four trials per component, a minimum of 24 calls per tuning
sample and the revised capture order, the independent BF16 gate/up
comparison passed (3.878 → 3.339 ms, 1.162×). The arms selected
different shared MLP schedules. Both were slower than the matched
eight-trial expert controls. Use the matched controls to estimate
the effect of activation storage.

```bash
python -m benchmarks.bench_moe_saved_product --trials 4 --calls-per-sample 24 --state gate_up_bf16 --output full.json
```

### Numerical checks

The kernel tests use an independent FP64 dot-product reference for each
explicit recipe. The gate/up modes round a separate copy of the two
preactivations at the requested precision before evaluating the SiLU
derivative. The reference retains the unmodified forward product. The
same 0.3% output and 0.6% gradient relative error gates apply to all
schedules against their own recipe.

I also checked a 32-step fixed-batch regression task with a single
width-128 layer, four experts, top-2, hidden width 64 and shared width
128. The four sequences had 79, 112, 162 and 159 tokens. AdamW used
a learning rate of 0.001 and gradient norm clipping at 1. The target
was 0.04 × sin(input). All runs started with MSE 0.000714. At step 32
the losses were 0.0001360 for recomputation and product storage,
0.0001358 for BF16 gate/up and 0.0001357 for MXFP8 gate/up. This
checks finite updates and fitting one batch. Generalization and
long-run convergence remain untested.

The route-gradient shortcut was evaluated separately on six synthetic
problems with 2,048 tokens and eight experts. Computing an unweighted
hidden gradient and taking its dot product with the saved product
changed route gradients by 2.62–2.74%. Moving routing weights after the
quantized down adjoint also changed hidden gradients by 3.79–3.81%.
The implementation retains the original weighted adjoint and evaluates
route gradients from BF16 expert outputs, replayed or saved.

## Packed byte training with 36 experts

[Training records and card crossover](moe36_training.json.gz) · [Benchmark](../../benchmarks/train_moe_convergence.py)

A 205.5M parameter bidirectional masked-byte encoder trained for 11,069
updates with 16,384 tokens per update. Each of its 24 width-512 blocks
uses top-6 routing over 36 width-128 experts and a width-256 shared expert.
Both arms save the shared MXFP8 product. They differ in the routed experts.
The runs shared the initial weights, batch stream, optimizer schedule and
78,821 validation targets. All weights and optimizer states remained finite.

| Routed state | Validation bits per target | Accuracy | Peak allocated GiB | Peak reserved GiB |
|---|---:|---:|---:|---:|
| Recompute | 0.35419 | 92.625% | 7.59 | 22.80 |
| MXFP8 gate/up | 0.35674 | 92.584% | 8.55 | 24.38 |

The original pair ran recomputation on the TUF and saved gate/up on the
Astral. Its 1.042× speed ratio includes a card difference. We swapped
cards for the first 1,920 updates, preserving the 11,069-step learning
rate and masking schedules. Comparing the same prefix on each card gave
103,714 → 104,282 tokens/s on the TUF and 107,416 → 108,029 on the
Astral. The geometric mean gain was **0.56%**, inside the 2% noise band.
The extra memory was measurable. One seed cannot establish equivalent
convergence or a general advantage for either policy.

To repeat the paired training, use a fresh output directory, a uint16
FineWeb byte corpus and two idle GPUs. The script calibrates a shared
step count for the time budget. The archive includes the corpus hash,
per-arm configurations, validation records and matched timing windows.
The optional crossover in this study used a shorter run with the
original schedule horizon and omitted the final checkpoint.

```bash
run=(python -m benchmarks.train_moe_convergence --output runs/moe36 --minutes 30)
CUDA_VISIBLE_DEVICES=0 "${run[@]}" --arm recompute &
first=$!
CUDA_VISIBLE_DEVICES=1 "${run[@]}" --arm gate_up_mxfp8 &
second=$!
wait "$first" && wait "$second" && "${run[@]}" --arm compare
```
