# Training a 1B bidirectional MoE on packed TinyStories

[Interactive curves](index.html) · [Validation and training intervals](curves.csv) · [Timing, shapes and hashes](results.json)

**Both models completed 2,499 optimizer updates from initialization.** On held-out text with natural story boundaries, training with those boundaries reduced final byte loss by 2.4%. The two models differed by seven correct byte predictions. On fixed-window evaluation the fixed-trained model won on both measures.

| Training layout | Story byte loss | Story accuracy | Fixed byte loss | Fixed accuracy |
|---|---:|---:|---:|---:|
| Fixed 512 | 0.09140 | 97.263% | 0.10940 | 96.743% |
| Story boundaries | 0.08919 | 97.240% | 0.13205 | 96.187% |

Averaging the last five evaluations on stories gives 0.09448 loss and 97.14% accuracy for fixed training, versus 0.09140 and 97.23% for packed. These are repeated evaluations of the same text. Including the 36 separator targets changes the final story scores to 0.09469 and 97.179% for fixed versus 0.08908 and 97.244% for packed. The effect of separator targets matters most when a model trained on complete stories sees arbitrary cuts.

| Training layout | Median step | P95 | P99 | Training tokens/s | With validation | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Fixed 512 · GPU 1 | 204.03 ms | 204.98 | 206.48 | 250,950 | 241,487 | 8m 50s |
| Story boundaries · GPU 0 | 224.22 ms | 253.96 | 258.01 | 221,903 | 212,036 | 10m 03s |

The timing distributions use 2,494 steps per arm. Every recorded training metric was finite. Neither optimizer needed a delayed expert packing repair. Over the last 100 updates the median gradient norms before clipping were 0.248 and 0.238 respectively. Neither run clipped in that window. Both selected the same kernel schedules.

**Time to quality.** The first recorded 95%, 96% and 97% byte accuracies on packed validation came at 238, 302 and 445 seconds with fixed training and 239, 292 and 471 seconds with packed training. Each observation is 75 steps apart except the last. At 525 seconds packed training had reached step 2,175 with 0.09638 loss and 97.14% accuracy. Fixed training finished at 530 seconds with 0.09140 and 97.26%. For this corpus, fixed training plus story-aware evaluation is a competitive option where mixing unrelated documents during training is acceptable.

### Same-device check

On GPU 1 the 64 [paired forward and backward timings](fixed.timing.json) averaged **163.08 ms fixed and 180.61 ms packed**, or 10.75% more time for 2.07× the logical attention pairs. The packed minus fixed time correlated with the pair count at Pearson r = 0.999. The lightest quartile averaged 1.46× the pairs and 8.44 ms extra. The heaviest averaged 3.30× and 35.32 ms extra. These are measurements of the entire forward and backward path. They provide no separate estimate for offset processing alone.

| Layout | Median F+B | P95 | P99 |
|---|---:|---:|---:|
| Fixed | 162.98 ms | 163.89 ms | 164.10 ms |
| Packed | 174.77 ms | 200.09 ms | 205.29 ms |

### Routing quality and checkpoint verification

On naturally packed held-out text at 51,200 tokens per pool, each row below covers 2,457,600 token-layer decisions. All expert capacities and inverse maps passed.

| Trained on | Top-4 mass retained | Greedy ID overlap | Token retention P1 | Worst sequence mean in any layer |
|---|---:|---:|---:|---:|
| [Fixed windows](fixed.json) | 89.31% | 52.58% | 37.98% | 72.38% |
| [Packed stories](story.json) | 89.10% | 50.88% | 43.44% | 74.71% |

The packed-trained model retained slightly less aggregate mass but more at the low end. Holding weights fixed, the switch from fixed to story evaluation at 51,200 tokens changed aggregate mass by at most 0.23 percentage points. The roughly 50% agreement in expert IDs understates how much probability mass survives balancing.

The restored checkpoints reproduced all four original validation accuracies exactly, with absolute loss differences below 0.00000001. A paired bootstrap of 16 held-out pools on story evaluation gives a 95% interval of −0.00566 to +0.00114 for packed minus fixed byte loss and −0.185 to +0.153 percentage points for accuracy. Both include zero. The calculation resamples 16 pools with replacement 20,000 times using NumPy seed 742, then divides each paired difference in sums by the resampled byte count. This measures uncertainty over validation pools only.

[Compressed step records, validation logs and tuning decisions](records.json.gz) contain no text or weights.

## What changed between runs

Both models start from the same weights and see the same 127,948,800 tokens in the same order. The original corruption masks exactly 77 of every 512 positions before rebatching. Keeping those masks gives 7,700 targets per update and 19,242,300 total. Masks are uniform within each original window. The masking rate per story can vary.

* **Fixed** resets attention, FP32 rotary positions and soft Sinkhorn every 512 tokens.
* **Packed** resets at each uncorrupted story delimiter (ID 256), included as the last token of the preceding story. A batch boundary also ends the current fragment. Of 2,498 interior batch edges, 2,496 cut through a story. There is no additional splitting, sorting or token padding. Each graph accepts 100 sequence slots. Repeated terminal offsets mark empty slots.
* **Both** run one pooled QB assignment and repair per layer over the whole batch. Every token gets four distinct experts, giving each of 100 experts 2,048 rows. Hard assignments can depend on other stories sharing the pool. Attention stays within each segment.

The 12-layer model has width 1,024, 16 bidirectional heads of width 64, and routed and shared SiTU experts of hidden width 256. It has 1,004,642,008 parameters, 98,672,344 active per token. The recipe uses RMSNorm with packed QKV inputs, QK normalization, MXFP8 attention, NVFP4 projections and experts, prepacked Muon with headwise QKV, FP32 optimizer state, learning rate 0.0003, weight decay 0.01 and global gradient clipping at 1.0. Initialization uses seed 742. The training RNG is reset to 933 after graph capture.

Both variants use a single 100-slot attention launch per layer with a common upper bound of 4,608 and the [wide schedules](../wide/README.md). The packed run has 145,585 nonempty fragments ranging from 1 to 4,541 bytes, median 782, P95 1,714 and P99 2,417. Batches contain 28–81 nonempty fragments. The sum of squared lengths is 135.35 billion versus 65.51 billion per head per layer over the run. This is a logical pair count. It excludes kernel tile rounding.

## How to read the comparison

Validation uses the same disjoint 204,800 held-out tokens in 16 pools of 12,800. Every 75 updates and at the end, each model scores both layouts. These evaluations use identical labels. Of 30,800 targets, 36 are separators whose position is partly revealed by the layout. The default graph filters these labels after the 257-way softmax, retaining 30,764 targets. The full loss still includes them during training. The held-out text has shorter fragments than the training stream, with a maximum of 1,356. A single training seed cannot establish a general quality advantage.

The step timer includes copying a pinned batch, updating offsets and rotary tables, full forward and backward graph replay, optimizer work and synchronizing the metrics. The rate uses total tokens divided by total measured time after dropping the first five updates. The wall-clock curve starts at the end of initial validation and includes optimizer capture, in-run validation and logging. It ends at final validation before checkpoint serialization. Each arm ran on its own RTX 5090. The throughput difference includes device variation and changes in attention work, context and routing. It cannot isolate the overhead of passing offsets.

## Verification

The input hashes cover the raw train and validation regions, masked IDs, target positions, labels, model initialization and rebatching. Before the first update the validation graph ran fixed → packed → fixed and matched eager results each time. The report checks exact agreement between devices on the two initial evaluation layouts.

Fresh training is not bitwise reproducible. On the same GPU, eight-update replays of the original and consolidated trainers selected identical schedules and matched the archived first forward loss and accuracy exactly. The first gradient norms were 98.031 and 98.040 versus 98.021 archived. The maximum absolute training loss differences from the archive across those updates were 0.0253 and 0.0268 respectively. These short replays check the training path. The full learning curves above come from the original runs.

The [checkpoint audit](../../../benchmarks/audit_packed_text.py) reads each layer’s actual soft probabilities and returned inverse map before the FFN combines its experts. It checks exact capacities, distinct experts and the token round trip. The mass statistic divides total selected probability by total greedy top-4 probability over all tokens and layers. A token's ratio and the mean of token ratios in a sequence are separate statistics. Empty slots do not count. The 12,800-token evaluation duplicates the training-time validation pools. The 51,200-token evaluation repacks those held-out tokens at training capacity and uses the ordinary evaluation schedule.

The additional timing pass holds the fixed-trained weights constant on one device. It selects 64 batches at equally spaced quantiles of attention work, shuffles them, then measures both layouts on every batch with the same RNG state. Four warmup pairs are discarded. Each of the four 16-pair blocks repeats either `ABBABAAB` or `BAABABBA`, choosing the former for the outer blocks, with four seconds between blocks. Timings include input staging, offset and rotary refresh, forward, backward and scalar synchronization. This pass omits optimizer updates and validation.

## Reproduction

Use the masked-byte inputs from `benchmarks.train_packed_1b.prepare`. To create a fresh input directory, call that function with an empty directory as a `Path` and the original byte-token shard in `training_data`. Use separate output roots with copies of the same warmed 2,048-row optimizer cache under `nv-cache` when available. With a cold cache, check the recorded schedule choices.

```bash
export RTX_ROUTING_HARD_CACHE_ENTRIES=32 PYTORCH_ALLOC_CONF=expandable_segments:True
export CUBLAS_WORKSPACE_CONFIG=:4096:8
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_packed_text story --work "$WORK" \
    --root "$RUN/packed" --revision "$(git rev-parse HEAD)" --save &
packed_pid=$!
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.train_packed_text fixed --work "$WORK" \
    --root "$RUN/control" --revision "$(git rev-parse HEAD)" --save
wait "$packed_pid"
python -m benchmarks.report_packed_text "$RUN/control/fixed" "$RUN/packed/story" "$RUN/report"
python -m benchmarks.audit_packed_text --work "$WORK" --run "$RUN/control/fixed" --out "$RUN/report/fixed.json" --paired
python -m benchmarks.audit_packed_text --work "$WORK" --run "$RUN/packed/story" --out "$RUN/report/story.json"
python -m pytest -q tests/test_packed_text.py tests/test_packed_batch.py
```

The study used a working tree based on `9b2f4c4`, Torch 2.15.0+cu132 and CuTe DSL 4.9.0. No production defaults changed. The benchmark uses an adapter for the packed training model and its optimizer-owned projections.
