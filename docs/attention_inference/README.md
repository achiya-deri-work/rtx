# MXFP8 attention for frozen models on SM120

For models using `rtx.MXFP8Attention`, see [frozen projections, reusable encoder memory and incremental decode](../flash_attention.md#projected-inference-with-cached-kv).

Use the existing projections, positional encoding, normalization and output projection. At the attention call, supply post-RoPE BF16 tensors and request MXFP8 explicitly. No weight conversion, fine-tuning, or calibration is required for the operation.

```python
import torch
import rtx

@torch.no_grad()
def attend(q, k, v, causal=False):
    return rtx.flash_attention(q, k, v, causal=causal, inference_precision="mxfp8")
```

The output is BF16 in the query layout. Dense inputs use `[B,S,H,D]`. Packed inputs use `[T,H,D]` with contiguous int32 CUDA prefix sums, including the initial zero and final token count. The caller provides valid monotonically nondecreasing offsets and bounds covering every sequence on every replay. Repeated offsets represent empty sequences. Q and K may have different lengths. Causal masking aligns the bottom right. An entirely masked row returns zero.

```python
# q, k, v come from a model with 8 query heads and 2 KV heads.
q = torch.randn(384, 8, 64, dtype=torch.bfloat16, device="cuda")
k, v = torch.randn(2, 384, 2, 64, dtype=torch.bfloat16, device="cuda")
cu = torch.tensor([0, 128, 384], dtype=torch.int32, device="cuda")
with torch.inference_mode():
    y = rtx.flash_attention(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu,
                            max_seqlen_q=256, max_seqlen_k=256,
                            inference_precision="mxfp8")
```

Widths 64 and 128 are supported for MHA and GQA. The inference option rejects sink logits, prequantized Q/K and backward. Omit the option for the existing [BF16 and MXFP8 Q/K training paths](../flash_attention.md).

The direct API defaults to CuTe DSL for both head dimensions and both mask modes with the standard attention scale. Nonpositive scales and bidirectional head dimension 64 with a scale other than 0.125 use Triton. `rtx.autotune.tune_flash_attention` can compare both implementations for a particular layout with a positive scale. Preparation and the attention kernel run inside one CUDA custom operator with a fake implementation for graph tracing.

To use CuTe for every eligible PyTorch Flash call, select [`RTX_MXFP8_CUTE` under `torch.inference_mode()`](../flash_attention.md#use-pytorch-sdpa-and-varlen_attn). This also produces the FP32 log-sum-exp PyTorch requests. The direct API skips that output.

## Numerical contract

Q and K use E4M3 payloads with one power-of-two scale per row and 32 channels. V uses one scale per sequence-local 32×32 square. Both QK and PV use native scaled tensor-core products. Online softmax uses FP32 maxima and denominators. The numerator uses E4M3 exponentials scaled by 256. The kernel omits saved training statistics. CuTe packs K and V together, then quantizes Q in registers as each attention tile starts. It reads aligned, unit-last-stride inputs directly, including interleaved projection views. The direct API copies inputs when feature strides, vector alignment or address ranges require it.

V scaling can depend on other tokens within its square even when the logits are causally masked. Use BF16 when strict prefix invariance is required. The prompt adapter retains the original BF16 KV cache and uses native Torch FlashAttention for one-token appends. It provides no KV capacity saving. Do not pass an arbitrary padding or local mask to the dense example. Pack unpadded sequences or retain the model's original masked implementation.

## End-to-end inference without training

The frozen-model and synthetic results below were measured with the original Triton inference implementation. They predate the CuTe provider.

We changed only the attention calculation on three frozen BF16 checkpoints. The biggest end-to-end gains were on high-resolution DINOv3 and long-context Ettin. For short inputs the change was often within a few percent. All timing rows use batch latency, not latency per individual input. Candidate time comes from the pairing with FA4. A ratio above 1 favors the candidate.

| Model | Input | Batch | FA2 ms | FA4 ms | RTX BF16 ms | Candidate ms | vs FA2 | vs FA4 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| DINOv3 | 224×224 | 8 | 1.485 | 1.455 | 1.462 | 1.464 | 1.013× | 0.994× |
| DINOv3 | 512×512 | 8 | 6.364 | 6.136 | 6.128 | 6.059 | 1.056× | 1.015× |
| DINOv3 | 1024×1024 | 4 | 16.356 | 16.111 | 16.077 | 13.857 | 1.176× | 1.162× |
| Ettin | 512 tokens | 8 | 4.506 | 4.497 | 4.498 | 4.437 | 1.016× | 1.014× |
| Ettin | 2,048 tokens | 4 | 10.122 | 9.972 | 9.976 | 9.468 | 1.071× | 1.053× |
| Ettin | 4,096 tokens | 2 | 11.488 | 11.190 | 11.192 | 10.090 | 1.142× | 1.109× |
| TinyLlama | 512 tokens | 1 | 8.239 | 8.118 | 8.114 | 8.157 | 1.010× | 0.995× |
| TinyLlama | 2,048 tokens | 1 | 27.323 | 26.393 | 26.414 | 25.959 | 1.057× | 1.017× |
| TinyLlama | 2,048 tokens | 4 | 105.259 | 103.959 | 104.021 | 101.901 | 1.036× | 1.020× |
| TinyLlama | 1,983 + 1 cached | 1 | 2.591 | 3.034 | 3.032 | 2.594 | 0.999× | 1.170× |

The cached row uses **BF16 FA2 for the appended token**, after an MXFP8 prompt. Its advantage over FA4 comes from selecting FA2 for decode. The 0.999× result versus FA2 shows that no per-token MXFP8 acceleration is claimed. These timings include the transformer blocks, with last-token logits for TinyLlama. The DINOv3 and Ettin comparisons cover the backbone, including the BF16 layers left in place. Separate cards ran the encoder and decoder studies. Each pair ran on one RTX 5090 with Torch 2.14.1+cu132.

### DINOv3

The first two most sensitive blocks in a [single-layer screen](calibration.json) on 32 calibration images were 0 and 2, zero-indexed. Keeping those two in BF16 and using MXFP8 in the other ten recovered most of the feature similarity. That is the policy timed above. Calibration used rows 2,048 through 2,079 and did not update weights. The table below uses separate images at 512×512.

| Policy | Mean CLS cosine | Mean patch cosine | Correct 1-NN queries |
|---|---:|---:|---:|
| BF16 FA2 | 1.00000 | 1.00000 | 475 / 512 |
| [MXFP8 in all blocks](dino_all.json) | 0.96512 | 0.98467 | 467 / 512 |
| [BF16 in 0 and 2](dino.json) | 0.99752 | 0.99888 | 474 / 512 |

At [1,024×1,024](dino1024.json) the same policy gave mean CLS cosine 0.99723 and patch cosine 0.99872. It got 393 of 512 nearest-neighbor decisions correct versus 396 for FA2 and 397 for FA4. All comparisons use a fixed input resolution within each pair. The primary signal is feature drift, and upsampled CIFAR-10 does not establish performance on high-resolution photographs.

### Ettin

[The encoder comparison](ettin.json) scored 29,402 masked tokens. FA2 and the mixed encoder respectively reached masked perplexity 4.88800 and 4.88807 with top-1 accuracy 68.016% and 68.118%. The predictions agreed on 96.65% of targets. Mean final token cosine was 0.99719. The difference in aggregate accuracy is small and does not imply identical predictions.

The [4,096-token check](ettin4096.json) regroups the same text into 48 longer blocks. For 29,402 targets, masked perplexity went from 4.48565 to 4.48961 (+0.088%). Accuracy went from 69.393% to 69.342%, with 97.08% top prediction agreement. Mean final token cosine was 0.99723.

### TinyLlama

[All 341,468 WikiText-2 targets](tiny_quality.json) gave perplexity 7.77047 under FA2, 7.76981 under FA4 and 7.81903 under the public MXFP8 path. Relative to FA2 this is +0.625% perplexity. Accuracy changed from 55.940% to 55.817% and top predictions agreed 95.84% of the time. [Prompt timing and cached appends](tiny_time.json) use this policy. The [earlier square-Q/K study](../tinyllama_attention/README.md) uses a different representation and includes the cost of quantizing a growing KV cache.

The [cached evaluation](tiny_decode.json) scored 3,072 teacher-forced appends across 48 prompts. BF16 FA2 gave perplexity 6.69210 versus 6.69038 after an MXFP8 prompt with FA2 appends. The paired 95% window bootstrap interval for relative change was −0.24% to +0.19%. Top predictions agreed 98.21% of the time. The mixed path retains a BF16 cache, so this comparison does not demonstrate memory savings or free-running generation quality.

For a more conservative option, we [ranked individual layers](tinycal.json) by KL divergence from FA2 on the first 4,096 token IDs of a separate FineWeb-Edu sample, in two 2,048-token blocks. Keeping blocks 8, 6, 13 and 9 in BF16 improved [WikiText-2 perplexity](tiny_select.json) to 7.80277, about 0.42% above FA2, while keeping 18 layers in MXFP8. This selection is checkpoint specific. The [selective timing run](tiny_select_time.json) reached 1.006× FA4 at batch one and 1.014× FA4 at batch four for 2,048-token prompts. This is a smaller speedup than using MXFP8 in all 22 layers.

## Forward-only results

[Raw timing blocks](forward.json) on a HOME RTX 5090, Torch 2.15.0+cu132 and Triton 3.9.0. MXFP8 reached 1.888× FA2 and 1.466× upstream FA4 by equal-weight geometric mean across 24 shapes. Upstream FA4 was the faster external reference on each. Bidirectional workloads averaged 1.628× versus that reference and causal workloads averaged 1.295×. Relative L2 error against BF16 FA2 on the synthetic inputs ranged from 4.63% to 5.49%. Model quality requires a separate measurement.

The 16-image case uses two repetitions of 201, 401, 581, 1,029, 1,605, 2,309, 789 and 1,301 tokens. It exercises packed mixed image sizes. The dense DINO rows have six heads and include five special tokens. Timings are microseconds per complete attention call. The right column uses paired medians, so it can differ slightly from ratios of rounded times.

| Input | B | Length or range | Q / KV | Width | FA2 µs | FA4 µs | RTX BF16 µs | MX µs | MX vs best external |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| encoder-512 | 4 | 512 | 8 / 8 | 64 | 16.4 | 14.5 | 14.6 | 12.4 | 1.182× |
| encoder-2k | 4 | 2048 | 8 / 8 | 64 | 194.6 | 170.2 | 170.2 | 90.2 | 1.888× |
| images-16 | 16 | 201–2309 | 8 / 8 | 64 | 294.3 | 254.2 | 253.2 | 129.2 | 1.967× |
| decoder-2k | 2 | 2048 | 8 / 8 | 64 | 102.4 | 43.8 | 43.6 | 43.0 | 1.023× |
| gqa-2k | 1 | 2048 | 32 / 4 | 64 | 133.1 | 85.9 | 86.0 | 61.7 | 1.396× |
| ragged-gqa128 | 8 | 123–2048 | 8 / 2 | 128 | 224.9 | 166.0 | 166.0 | 118.0 | 1.412× |
| encoder-256 | 16 | 256 | 8 / 8 | 64 | 16.4 | 16.4 | 16.4 | 12.3 | 1.327× |
| encoder-1k | 8 | 1024 | 8 / 8 | 64 | 100.3 | 88.2 | 88.2 | 51.2 | 1.720× |
| encoder-4k | 2 | 4096 | 8 / 8 | 64 | 390.5 | 344.5 | 342.3 | 172.5 | 1.993× |
| encoder-8k | 1 | 8192 | 8 / 8 | 64 | 780.3 | 694.0 | 686.6 | 336.7 | 2.039× |
| dino-512px | 8 | 1029 | 6 / 6 | 64 | 86.1 | 69.7 | 69.7 | 53.3 | 1.310× |
| dino-1024px | 2 | 4101 | 6 / 6 | 64 | 306.1 | 255.1 | 254.4 | 150.5 | 1.700× |
| encoder128-1k | 4 | 1024 | 8 / 8 | 128 | 110.6 | 100.4 | 101.0 | 63.5 | 1.580× |
| encoder128-4k | 2 | 4096 | 8 / 8 | 128 | 820.5 | 666.8 | 665.4 | 422.2 | 1.580× |
| ragged-mha128 | 8 | 241–1997 | 8 / 8 | 128 | 280.3 | 235.8 | 236.7 | 149.4 | 1.580× |
| encoder-gqa128 | 4 | 2048 | 8 / 2 | 128 | 417.8 | 340.0 | 336.1 | 215.4 | 1.580× |
| decoder-512 | 8 | 512 | 8 / 8 | 64 | 28.7 | 14.5 | 16.0 | 16.5 | 0.883× |
| decoder-4k | 2 | 4096 | 8 / 8 | 64 | 242.3 | 167.4 | 167.6 | 116.7 | 1.452× |
| decoder128-1k | 8 | 1024 | 8 / 8 | 128 | 129.2 | 85.2 | 86.0 | 80.4 | 1.065× |
| decoder128-4k | 2 | 4096 | 8 / 8 | 128 | 457.3 | 327.8 | 337.6 | 250.0 | 1.318× |
| gqa-512 | 1 | 512 | 32 / 4 | 64 | 16.4 | 12.3 | 12.3 | 13.3 | 0.941× |
| gqa-8k | 1 | 8192 | 8 / 2 | 64 | 525.3 | 321.5 | 322.2 | 209.7 | 1.534× |
| ragged-decoder | 16 | 128–2048 | 8 / 8 | 64 | 163.5 | 157.0 | 156.0 | 88.4 | 1.775× |
| ragged-gqa64 | 16 | 129–2149 | 8 / 2 | 64 | 191.6 | 177.3 | 177.1 | 96.4 | 1.843× |

The implementation packs K and V together and quantizes Q in registers in the consuming kernel. Removing the standalone Q pack saves an intermediate write and read. Larger tiles reuse K/V across up to 128 query rows. Registers and shared memory constrain how much work fits at once, so 128-wide heads use more warps than 64-wide heads. Short causal grids use fewer rows per tile to expose more blocks. At 512 tokens the two measured causal workloads still favor BF16 FA4. Keep the BF16 path for those workloads or measure your own shape.

## Reproduce the forward comparison

```bash
python -m benchmarks.bench_attention
python -m benchmarks.bench_attention --suite broad --output forward.json
```

The default six cases need only the installed project and a free SM120 GPU. The 24-case suite adds short and long contexts, widths 64/128, regular and grouped heads, and uneven 16-sequence batches. The benchmark checks finiteness and relative L2 error against native BF16 FlashAttention before timing. Inputs are synthetic with seed 841 plus the case index.

To include upstream FA4, set `FA4` to the root of [the pinned checkout](https://github.com/Dao-AILab/flash-attention/tree/064643897f27c3d7b2058743d9e4dbdbf0d66325) and add `--fa4-source "$FA4"`. The loader verifies the CuTe source digest. Each baseline A runs against candidate B in four paired blocks, `ABBABAAB`, `BAABABBA`, `BAABABBA` and `ABBABAAB`. A four-second pause separates suite passes. Samples use CUDA events around ten graph replays by default. Each speed ratio is the median of four ratios of within-block median times. Higher than 1 favors MXFP8. The printed MX latency comes from its FA2 pairing. Timing includes packing Q/K/V from BF16 and excludes compilation, host dispatch, projection and backward.

## Frozen model protocol

Use Transformers 5.20.2, PyArrow, Pillow and tokenizers with the Torch 2.14.1 stack. The benchmark loads weights from local directories. Follow the model publishers' terms. The repository does not include weights, datasets or credentials.

- [DINOv3 ViT-S/16+](https://huggingface.co/facebook/dinov3-vits16plus-pretrain-lvd1689m/tree/c93d816fc9e567563bc068f01475bec89cc634a6) uses the [CIFAR-10 test parquet](https://huggingface.co/datasets/uoft-cs/cifar10/tree/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text). Quality uses the first 1,024 images resized to 512×512 by bicubic interpolation and normalized with ImageNet statistics. We compare CLS and patch cosine to FA2 on the same images. A fixed nearest-neighbor probe uses the first 512 images as a gallery and the next 512 as queries in each precision. Resizing small images tests feature drift and compute at larger sequence lengths. It does not establish high-resolution accuracy on natural imagery.
- [Ettin Encoder 68M](https://huggingface.co/jhu-clsp/ettin-encoder-68m/tree/ac19ae4bc51093b31c475665ac872a936d056cc2) uses 96 blocks of 2,048 WikiText-2 tokens with 15% masking and seed 841. All seven global attention layers switch. The other twelve retain a bidirectional radius of 64 with Torch windowed FlashAttention in every arm. Masked perplexity is the exponentiated mean loss on hidden tokens. Timings include the backbone through the final norm and exclude the vocabulary projection.
- [TinyLlama 1.1B](../tinyllama_attention/README.md) uses the same frozen BF16 weights and WikiText-2 test split as the earlier square-scaled experiment. The `prompt_mx` variant calls the public inference path on prompt attention and FA2 on single-token appends. Quality measures identical teacher-forced targets. Timing covers the full model through last-token logits and excludes tokenization and sampling.

The encoder runner validates the hook against native model SDPA and checks the number of replaced layers. It times frozen forward passes on resident GPU inputs with equal warmup and four paired timing blocks per comparison. Image preprocessing and host transfers are outside the timed region.

```bash
# DINO and ETTIN are local model directories. CIFAR and WIKI are test parquet files.
# TINY points to the folder prepared in the TinyLlama study.
python -m benchmarks.evaluate_encoder_attention dino "$DINO" "$CIFAR" --calibrate --output calibration.json
python -m benchmarks.evaluate_encoder_attention dino "$DINO" "$CIFAR" --fa4-source "$FA4" --keep-bf16 0 2 --output dino.json
python -m benchmarks.evaluate_encoder_attention dino "$DINO" "$CIFAR" --fa4-source "$FA4" --quality-only --output dino_all.json
python -m benchmarks.evaluate_encoder_attention ettin "$ETTIN" "$WIKI" --fa4-source "$FA4" --output ettin.json
python -m benchmarks.evaluate_encoder_attention dino "$DINO" "$CIFAR" --fa4-source "$FA4" \
  --keep-bf16 0 2 --quality-size 1024 --quality-only --output dino1024.json
python -m benchmarks.evaluate_encoder_attention ettin "$ETTIN" "$WIKI" --fa4-source "$FA4" \
  --samples 48 --quality-size 4096 --quality-only --output ettin4096.json
for mode in quality time decode; do
  python -m benchmarks.evaluate_tinyllama_attention "$TINY" --fa4-source "$FA4" \
    --backends fa2 fa4 rtx prompt_mx --mode "$mode" --output "tiny_$mode.json"
done
# FINEWEB is the sample/10BT shard from the 152M byte study.
python -m benchmarks.evaluate_tinyllama_attention "$TINY" --backends fa2 prompt_mx \
  --calibration-corpus "$FINEWEB" --output tinycal.json
python -m benchmarks.evaluate_tinyllama_attention "$TINY" --backends fa2 prompt_mx \
  --keep-bf16 8 6 13 9 --output tiny_select.json
python -m benchmarks.evaluate_tinyllama_attention "$TINY" --backends fa2 fa4 prompt_mx \
  --fa4-source "$FA4" --mode time --keep-bf16 8 6 13 9 --output tiny_select_time.json
```
