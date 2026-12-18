# Attention autotuning for packed training

For current APIs, results and reproduction commands see [Choosing an attention plan](plans.md). The following review predates the implementation. The original setup probe now exercises the new tuner.

Review of the working tree on `feature/qk-prologue` based on `da1362a`.
This is a design and measurement report. Runtime defaults are unchanged.

## Where selection happens today

| Path | Current selection | Useful change |
|---|---|---|
| [MXFP8SelfAttention](../../rtx/self_attention.py) | Panel schedule 8 by default. [Balanced](../../rtx/autotune/self_attention.py) times schedules 8 and 6 on one eager example. Captures include the projections and all requested gradients. The functional API uses 8. | Keep the panel implementation as the anchor. Compare small changes within it and validate the finalist on several packs. |
| [Offline projected experiments](../../rtx/autotune/mxfp8_attention.py) | Exact ordered lengths, budget and recipe determine the key. Starts at 0. Includes schedules with different dQ transport. | Keep this for research and reproduction. Reuse its paired timing, with separate candidate eligibility for the public training policy. |
| [Standalone Q/K prologue](../../rtx/autotune/qk_prologue.py) | Searches row and head tiles, warps and affine handling. | Keep its separate tuner. The [square producer](../../rtx/_qk_mxfp8_square.py) needs sequence boundaries. The public module currently passes `tuning_policy=False` and normally uses [paired backward](../../rtx/_qk_mxfp8_encoder.py). |
| [Ordinary BF16 FA4 forward](../../rtx/_fa4/sm120/runtime.py) and [backward](../../rtx/_fa4/sm120/bwd_runtime.py) | Tile and schedule heuristics, device-side varlen split planning where eligible, and separate scratch and reduction rules. | Keep these seeds. Investigate a few legal alternatives for wave occupancy, reuse and split cost on recorded weaknesses. Recheck resource and determinism contracts. |
| [Row-scaled Q/K attention](../../rtx/_qk_mxfp8_attention.py) | Shape predicates route to specialized or generic paths. | Keep the distinct operand and gradient contract. Check whether high-volume shapes fall through to the generic path. |
| [MXFP8 inference](../../rtx/_attention_inference.py) | Fixed 64/128 query rows, warps and stages from head width, mask and grid estimate. Q packs inline, K/V in advance. | A small forward-only choice of query tile and stages is attractive. Include packing and, for the PyTorch provider, LSE. Separate prefill, cross-attention and cache decode. |

The current module uses an exact host key for device, T, offset count, bound, model dimensions, mask, enabled transformations, epsilon, saved state and requested gradients. The persistent key adds a hardware fingerprint, software versions and source digest. Offset contents stay on the GPU. Two consequences matter for training.

* With stable T, slots and bound, a different first batch can set the permanent choice for many layers. Replaying that choice is legal for valid offsets. A new length distribution might change its performance.
* If T or the actual maximum is passed as a different integer every step, the in-memory dictionary and disk records can grow with the run. Cold balanced calls are rejected inside compilation or capture. Exact shape changes can also cause separate Dynamo, Triton or CUDA graph specialization. Sharing a tuning decision addresses only the search cost.

Current first use validates each requested result against the anchor at relative L2 0.005, then times two replays per sample in four blocks without pauses. It requires the alternative to win each block by over 1%. The comparison runs eager CUDA graphs even if deployment later uses ordinary Inductor. A rejected numerical trial leaves a process-local anchor. This is a relative implementation check. Independent FP32 references and training studies remain necessary.

## Matched experiment

Two idle-at-start HOME RTX 5090s, driver 595.112.07, Torch 2.15.0+cu132, Triton 3.9.0. GPU 0 ran bidirectional MHA, GPU 1 ran causal 4:1 GQA. Each A/B pair ran on a single card. Inputs were synthetic BF16 with 8 query heads, model width 8D, FP32 Q/K weights, log gains and RoPE tables. The graphs cover Q/K/V projection through output projection, input gradient and all parameter gradients. No optimizer, CPU dispatch or graph setup is timed. Gradients use saved square outputs and FP32 dQ. These comparisons test RTX dispatch, without any new FA2 or FA4 measurements.

Each of the four packs shares T = 16,384, 16 slots and bound 2,048. For each architecture, the same two graphs, inputs, weights, RoPE tables and upstream gradient are replayed with different offset values. Position tables are synthetic and held fixed to isolate segmentation. The image case uses square patch grids with sides 16, 16, 20, 28, 32, 40, 44, 44 twice.

| Pack | Lengths | Effective length | Active 64-row tiles per head |
|---|---|---:|---:|
| Flat | 16 × 1,024 | 1,024 | 256 |
| Images | 256–1,936 | 1,466 | 262 |
| Skew | (2,048, 1,792, 255, 1) × 4 | 1,824 | 260 |
| Empty slots | (2,048, 0) × 8 | 2,048 | 256 |

Effective length is `sum(L²)/T`, the average sequence length seen by a token. Bidirectional useful pairs per head are `sum(L²)`, causal pairs are `(sum(L²)+T)/2`. The first and last rows have identical active tile counts and a twofold difference in bidirectional pair work. The projection work stays fixed.

Each pair has a no-gap screen followed by ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four seconds between blocks and four replays per observation. Tables use the spaced run. Raw records include every block, error, source digest and observed pause. [Encoder data](encoder.jsonl) · [Decoder data](decoder.jsonl).

### Does the winner change with the offsets?

Each cell gives schedule 8 latency in µs, followed by the speedup over schedule 6 (reciprocal of the recorded median A/B ratio).

| Training workload | Flat | Images | Skew | Empty slots |
|---|---:|---:|---:|---:|
| Bidirectional MHA64 | 1,079 · 1.264× | 1,292 · 1.300× | 1,442 · 1.308× | 1,523 · 1.343× |
| Bidirectional MHA128 | 3,187 · 1.095× | 3,575 · 1.081× | 3,797 · 1.106× | 3,974 · 1.119× |
| Causal GQA64 | 698 · 1.094× | 814 · 1.095× | 863 · 1.120× | 935 · 1.094× |
| Causal GQA128 | 2,005 · 1.107× | 2,175 · 1.072× | 2,300 · 1.086× | 2,398 · 1.087× |

All 64 spaced block medians favored 8. All 16 short screens would also keep 8. Picking the best of these two per pack would have saved zero time over always using 8 on this sample. This result is specific to these two candidates on the 5090, these shapes and full training. It says little about other GPUs, inference, 4–8K sequences, changes of T, or better candidates. Individual samples in several blocks varied by over 2%. Small differences deserve independent repeats.

The schedules bundle several differences. [Forward](../../rtx/_qk_mxfp8_pv.py) changes statistics layout, warp count or tile width. [Backward](../../rtx/_qk_mxfp8_attention.py) changes traversal, prologue pairing, dV order and sometimes KV accumulation. For GQA128, 6 allocates dK/dV partials for eight query heads and 8 uses two KV heads. At this T, that alone changes FP32 temporary storage by 96 MiB. Keep a scratch limit on all candidate selection.

### What does the upper bound cost?

Here both arms use schedule 8 with identical data and actual lengths. Values above one favor the smaller bound.

| Training workload | Flat, 2,048 → 1,024 | Images, 4,096 → 2,048 |
|---|---:|---:|
| Bidirectional MHA64 | 0.956× | 1.008× |
| Bidirectional MHA128 | 0.999× | 1.003× |
| Causal GQA64 | 1.043× | 1.018× |
| Causal GQA128 | 0.994× | 1.022× |

The smaller image bound halves many launch grids, yet gains at most 2.2%. Empty CTAs return early. Grid waste alone is a poor estimate of time waste. The bound also controls code selection. With a 1,024 bound, 16 × 1,024 proves uniformity. This selects simplified address arithmetic, different backward panel grouping and, for bidirectional D64, different dV ordering. With a 2,048 bound the same rows run the ragged implementation. This argues for separating an eligibility proof from the performance choice.

Across the 24 comparisons, maximum relative L2 between implementations was 0.000047 for forward and 0.000608 or less for any checked gradient (rounded up). These are synthetic implementation comparisons. They do not measure model accuracy.

### Search cost

[Three fresh winner directories](setup.json) for the MHA64 image pack gave 176, 118 and 118 ms of synchronized wall time for `autotune_` after warming the default step. Each kept 8. A new layer loading the same disk winner took a median 0.58 ms. A repeated local lookup through `autotune_` took about 22 µs. These timings include Python and synchronization. They exclude fresh environment setup and do not predict cold compilation. Peak incremental allocated memory was 188.75 MiB during selection and 142.01 MiB for the normal eager step.

At the measured 1.292 ms replay time, even a hypothetical 2% reduction would take about 4,570 identical layer calls to repay a 118 ms search. Twelve layers sharing one plan would need about 381 steps at that shape. Include miss frequency, disk hits and deployment timing before enabling search by default.

### Isolating the uniform shortcut

On GPU 0, the [follow-up](uniform.jsonl) holds schedule 8, the 1,024 bound and every operand fixed. The [probe](../../benchmarks/review_attention_uniform.py) changes only the backward kernel's `UNIFORM_LEN` argument from 1,024 to zero during capture. This forces the legal offset-reading version on an actually uniform batch. It leaves the projection and square producers on their uniform paths.

| 16 × 1,024 | Uniform µs | Offset-reading µs | Uniform time / offset-reading time | Range of paired block ratios |
|---|---:|---:|---:|---:|
| Bidirectional MHA64 | 1,132.0 | 1,080.8 | 1.048× | 1.046–1.051 |
| Causal GQA64 | 701.1 | 729.5 | 0.962× | 0.958–0.968 |

The sign of both effects reproduced at the exact bound. Maximum relative L2 over the two checks was below 0.000171. The compiler specializes on this flag, so this isolates a backward policy choice, including its grouping and loop ordering. It does not isolate one instruction. The two workloads change both mask and grouping. Test causal MHA and bidirectional GQA before generalizing the rule.

## Recommended design

### 1. Keep separate records for legality, timing and reuse

* **Execution.** Preserve actual T, slots, upper bound, tensor metadata and device offsets for allocation and launch. A valid self-attention pack with `T == slots * bound` proves every slot is full. Keep alignment, batch divisibility, architecture and mask guards. A sample that happens to be uniform under a loose bound cannot establish that guarantee on future replay. Always allow the general offset-reading variant where safe.
* **Reusable policy.** Key on device and code versions, attention family, precision contract, layout, mask, head dimensions and ratio, projection width, gradient mask, state, execution mode, uniform eligibility and a bounded geometry class. Start with the packer's existing capacities. For 512–8,192 tokens per sequence, consider 512, 1,024, 2,048, 4,096 and 8,192 as upper bounds when the packer already knows a safe ceiling. Keep proven uniform lengths separate. For variable totals group comparable tile-wave counts by GPU size. Check feasibility again on the actual input. Exclude candidate choices whose scratch or tile requirements fail. Reuse a compatible schedule ID, never cached tensor addresses or an incorrectly rounded launch bound.
* **Evidence.** Retain exact lengths, ordering, selected flags, per-pack errors, timings, workspace, device, code revision, trial cost and command in the offline record. Weight examples by observed counts and elapsed cost. A holdout set should include previously unseen offsets and nearby totals. An ordered tuple remains useful in reproduction files.

### 2. Calibrate over a small distribution

Use length-only traces from the packer if available. The loader can retain CPU lengths before copying offsets. For GPU-only offsets, keep hot calls and CUDA graph replay free of device-to-host reads. Optional one-time sampling belongs in an explicit calibration phase. No extra model input is required for ordinary use.

Describe each pack by total tokens, live slots, upper bound, effective length, largest sequence share of work, tile tails and estimated active tiles for 32, 64 and 128 rows. For cross-attention use paired Q/K lengths and the actual mask. A squared-length proxy alone is only valid for self-attention. Preserve actual order when evaluating representatives because neighboring CTAs share cache. Start with a frequent pack, a high-cost long-tail pack and a tail-heavy or sparsely populated pack. Include shuffled and empty-slot examples in holdout.

Optimize `sum(frequency_i * time_i)` subject to numerical and memory constraints. Compare the best single choice with the per-pack best among tested alternatives on holdout. Measure the cost of selecting among multiple choices as part of the latter. If winners change but switching saves less than the measurement noise or dispatch cost, use one plan. Split only when repeated held-out results justify the extra variants. A practical starting gate is 2% aggregate improvement with no repeated regression above 3% on a priority pack. These thresholds are proposals.

For true crossovers, use a few host-known classes if the packer already provides those classes. Select before capture and keep one graph per existing shape class. With offsets known only on device, prefer a single robust plan first. A compact device-side list of active tiles, built once per pack and shared across layers, is a subsequent experiment for severe skew. Include list construction, memory, CTA occupancy and graph-safe lifetime in its cost. Simply launching fewer early-return CTAs gave little leverage on the tested images.

### 3. Give the tuner competitive alternatives

1. **Backward traversal first.** Decouple the uniform proof from the chosen implementation in [backward dispatch](../../rtx/_qk_mxfp8_attention.py). For proven uniform cases, compare both variants. For ragged images test one versus two neighboring sequences, dV placement and alternating KV traversal separately in [the kernel](../../rtx/kernels/qk_mxfp8_packed.py). Preserve odd-batch legality and FP32 accumulation. The [prior phase study](../fa4_5090_survey/mx_followup/panels/README.md) puts backward at 29–68% of the measured projected region, which excluded input projection.
2. **Forward width and stages.** Start with 64 versus 128 query rows at D128 and around the short causal threshold. Keep descriptor alignment guards. The [earlier measurements](../fa4_5090_survey/mx_followup/panels/rows/README.md) found wider queries improved ragged D128 reuse but increased spills. Check forward-only and training separately. Do not time backward during inference search.
3. **GQA scratch and reduction.** Offer compact FP32 KV reduction versus partitioned FP32 partials only when both meet the memory budget and gradient checks. Avoid timing a weaker recipe. Consider optimizing the expensive projection-gradient and packing phase at short sequences only after profiling.
4. **Separate kernels from bundles.** Use a small immutable internal plan passed as scalar decisions through the existing registrations. Couple the statistics layout and producer/consumer interfaces. Keep the prologue, projection GEMMs and logical views visible to Inductor. Use phase timing to prune, then compare two or three full-sublayer finalists. Never search a Cartesian product of all flags. Keep precision, Q/K reconstruction policy, learned gains, sink semantics, dropout and deterministic requirements outside schedule search.

### 4. Rollout and validation

* **Now.** Keep `autotune="off"` for the measured 5090 buckets. The established panel implementation is a useful seed. Retain exploratory search on unfamiliar devices and workloads. Recheck any candidate in ordinary compiled training before claiming a model gain.
* **First patch.** Put the uniform backward decision behind a private switch. Test both masks and both head groupings at D64, 512–4,096 plus an 8K sentinel. Confirm D128 separately. Include image-shaped packs, odd batches, repeated offsets, single-token tails and changing offsets under replay. Check outputs, all gradients, peak memory, two pending forwards and both supported Torch builds.
* **Next patch.** Add multi-example calibration alongside `autotune_`, using the existing winner lock and persistent store. Share immutable winners across matching layers. Bound in-process entries. Version the key when plan semantics or eligibility change. Add a cache-only policy with safe seed fallback for unseen buckets and allow preloading outside compilation. Log cold time, hit rate, variants compiled and measured break-even steps. Keep search and file I/O outside replay. Compare compiled, eager and graph rankings explicitly.
* **Rollout decision.** Validate on real held-out image packs and mixed text batches, then a second GPU class. Distinguish full training, partial gradients and forward-only inference. Recheck 512, 1K, 2K, 4K and an 8K outlier around decision boundaries. Reuse existing FA baselines unless the math, measured boundary or external speed claim changes. Add a length-aware runtime branch only after measuring a material advantage over the best fixed legal schedule.

## Reproduce

Run from the repository root. Use one idle GPU per simultaneous process. Run the final two commands after the paired comparisons finish. Each command writes a new record to standard output.

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.review_varlen_attention encoder > encoder.jsonl
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.review_varlen_attention decoder > decoder.jsonl
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.review_attention_setup > setup.json
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.review_attention_uniform > uniform.jsonl
```

The [main probe](../../benchmarks/review_varlen_attention.py) uses the repository's paired CUDA graph timer. The [setup probe](../../benchmarks/review_attention_setup.py) uses isolated winner directories. Performance measurements here are separate from qualification on trained data.
