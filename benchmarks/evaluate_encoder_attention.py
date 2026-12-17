"""Frozen DINOv3 and Ettin. Keep projections, RoPE and local attention intact."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.varlen import varlen_attn

from benchmarks.bench_attention import capture
from benchmarks.bench_rtx_fa4 import backend_api
from benchmarks.evaluate_tinyllama_attention import offsets, paired_times
from rtx import flash_attention


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class EncoderAttention:
    def __init__(self, args):
        self.name = "fa2"
        self.keep = set(args.keep_bf16)
        self.layer_ids = {}
        self.calls, self.sources = {}, {}
        self.global_layers = self.local_layers = 0
        for key in ("fa2", "rtx", "fa4"):
            if key == "fa4" and not args.fa4_source:
                continue
            self.calls[key], info = backend_api(key, args)
            self.sources[key] = {k: v for k, v in info.items() if k != "module"}

    def __call__(self, module, query, key, value, attention_mask, *, scaling, dropout,
                 sliding_window=None, **kwargs):
        if attention_mask is not None or dropout or module.training or module.is_causal:
            raise ValueError("expected unpadded bidirectional inference")
        q, k, v = (t.transpose(1, 2) for t in (query, key, value))
        if sliding_window is not None:
            # ModernBERT passes the inclusive radius plus one to flash backends.
            self.local_layers += 1
            b, n = q.shape[:2]
            cu = offsets(b, n, q.device)
            radius = sliding_window - 1
            if radius != 64:
                raise ValueError("unexpected local radius")
            local = varlen_attn(q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1),
                                cu, cu, n, n, scale=scaling, window_size=(radius, radius))
            return local.view_as(q), None
        self.global_layers += 1
        layer = self.layer_ids.setdefault(module, len(self.layer_ids))
        if self.name == "mx" and layer in self.keep:
            return self.calls["fa2"](q, k, v, causal=False, scale=scaling), None
        if self.name == "mx":
            return flash_attention(q, k, v, scale=scaling, inference_precision="mxfp8"), None
        return self.calls[self.name](q, k, v, causal=False, scale=scaling), None


def images(path, count):
    import pyarrow.parquet as pq
    from PIL import Image
    table = pq.read_table(path).slice(0, count)
    pixels = np.stack([np.asarray(Image.open(io.BytesIO(x["bytes"])).convert("RGB"))
                       for x in table["img"].to_pylist()])
    x = torch.tensor(pixels, device="cuda").permute(0, 3, 1, 2).float() / 255.
    return x, torch.tensor(table["label"].to_pylist(), device="cuda")


def image_batch(x, size):
    x = F.interpolate(x, (size, size), mode="bicubic", align_corners=False).clamp_(0, 1)
    mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
    std = x.new_tensor([.229, .224, .225])[None, :, None, None]
    return ((x - mean) / std).bfloat16()


def text_batch(path, folder, size, count):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    tokens = Tokenizer.from_file(str(folder / "tokenizer.json"))
    text = "\n\n".join(pq.read_table(path, columns=["text"])["text"].to_pylist())
    ids = tokens.encode(text, add_special_tokens=False).ids
    original = torch.tensor(ids[:size * count], device="cuda").view(count, size)
    mask = torch.rand(original.shape, generator=torch.Generator().manual_seed(841)) < .15
    mask = mask.cuda()
    return original.masked_fill(mask, tokens.token_to_id("[MASK]")), mask, original


def calibrate_vision(encode, hook, path):
    # Disjoint from the reported evaluation images. Rank single-layer sensitivity.
    images_in, _ = images(path, 2080)
    batch = image_batch(images_in[2048:], 512)
    hook.name = "fa2"
    ref = encode(batch).float()
    hook.name = "mx"

    def agreement(keep):
        hook.keep = set(keep)
        hidden = encode(batch).float()
        cos = F.cosine_similarity(ref, hidden, dim=-1)
        return dict(bf16=sorted(keep), cls=cos[:, 0].mean().item(), patches=cos[:, 5:].mean().item())

    layers = set(range(12))
    singles = [agreement(layers - {idx}) for idx in range(12)]
    order = sorted(range(12), key=lambda i: singles[i]["cls"])
    candidates = [agreement(order[:n]) for n in range(6)]
    return dict(single_mx=singles, sensitivity_order=order, candidates=candidates)


def quality(model, encode, hook, args):
    totals = {}
    names = [*hook.calls, "mx"]
    vision = args.model == "dino"
    if vision:
        x, labels = images(args.data, args.samples)
    else:
        x, masks, original = text_batch(args.data, args.folder, args.quality_size, args.samples)
    cls = {k: [] for k in names}
    rows = {k: [] for k in names}
    for i in range(0, len(x), 4):
        batch = x[i:i+4]
        if vision:
            batch = image_batch(batch, args.quality_size)
        else:
            selected = masks[i:i+4]
            targets = original[i:i+4][selected]
        for name in names:
            hook.name = name
            hidden = encode(batch).float()
            if not torch.isfinite(hidden).all():
                raise RuntimeError("nonfinite encoder features")
            if name == "fa2":
                ref = hidden
            if vision:
                cls[name].append(F.normalize(hidden[:, 0], dim=-1))
                rows[name].append(F.cosine_similarity(hidden[:, 5:], ref[:, 5:], dim=-1).mean(1))
            else:
                logits = model.decoder(model.head(hidden[selected].bfloat16())).float()
                choices = logits.argmax(-1)
                if name == "fa2":
                    ref_choices = choices
                rows[name].append(torch.stack((F.cross_entropy(logits, targets, reduction="sum"),
                                               (choices == targets).sum(), (choices == ref_choices).sum(),
                                               selected.sum(), F.cosine_similarity(hidden, ref, dim=-1).sum())))
    if vision:
        # First half is a fixed nearest-neighbor reference gallery. No fitting.
        half = len(labels) // 2
        for name in names:
            z = torch.cat(cls[name])
            if name == "fa2":
                dense = z
            pred = labels[(z[half:] @ z[:half].T).argmax(1)]
            totals[name] = dict(cls_cosine=(z * dense).sum(1).mean().item(),
                                patch_cosine=torch.cat(rows[name]).mean().item(),
                                correct=int((pred == labels[half:]).sum()), queries=len(pred))
    else:
        for name in names:
            loss, hits, same, count, sim = torch.stack(rows[name]).double().sum(0).tolist()
            totals[name] = dict(targets=int(count), nll=loss/count, masked_ppl=math.exp(loss/count),
                                accuracy=hits/count, agreement=same/count, token_cosine=sim/x.numel())
    return totals, x


@torch.no_grad()
def run(args):
    import transformers
    from transformers import AttentionInterface, DINOv3ViTModel, ModernBertForMaskedLM

    vision = args.model == "dino"
    cls = DINOv3ViTModel if vision else ModernBertForMaskedLM
    model, info = cls.from_pretrained(args.folder, local_files_only=True, output_loading_info=True,
                                      dtype=torch.bfloat16, attn_implementation="sdpa")
    if any(info.values()):
        raise ValueError(str(info)[:500])
    model.eval().cuda()
    hook = EncoderAttention(args)
    AttentionInterface.register("encoder_eval", hook)

    def encode(x):
        return (model(x) if vision else model.model(x)).last_hidden_state

    if vision:
        sample = image_batch(images(args.data, 2)[0], 224)
    else:
        sample = text_batch(args.data, args.folder, 512, 2)[0]
    native = encode(sample).float()
    model.config._attn_implementation = "encoder_eval"
    hooked = encode(sample).float()
    expected = (12, 0) if vision else (7, 12)
    if (hook.global_layers, hook.local_layers) != expected:
        raise RuntimeError((hook.global_layers, hook.local_layers))
    agreement = F.cosine_similarity(native, hooked, dim=-1).mean().item()
    print("Native SDPA vs hooked BF16 mean token cosine", agreement, flush=True)
    if not agreement > .99:
        raise RuntimeError("check the encoder adapter")
    timings = []
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        if args.calibrate:
            return calibrate_vision(encode, hook, args.data)
        scores, x = quality(model, encode, hook, args)
        print(scores, flush=True)
        if not args.quality_only:
            cases = [(8, 224), (8, 512), (4, 1024)] if vision else [(8, 512), (4, 2048), (2, 4096)]
            for b, size in cases:
                batch = image_batch(x[:b], size) if vision else x.flatten()[:b*size].reshape(b, size)
                hook.name = "mx"
                candidate = capture(encode, (batch,), {})
                for key in hook.calls:
                    hook.name = key
                    base = capture(encode, (batch,), {})
                    pair = paired_times(base[0], candidate[0], 8)
                    timings.append(dict(batch=b, size=size, baseline=key, **pair))
                    print(b, size, key, pair["speedup"], flush=True)
    weight = "model.safetensors" if vision else "pytorch_model.bin"
    return dict(model=args.model, weights_sha256=digest(args.folder / weight), corpus_sha256=digest(args.data),
                torch=str(torch.__version__), transformers=transformers.__version__, gpu=torch.cuda.get_device_name(),
                samples=args.samples, quality_size=args.quality_size, keep_bf16=args.keep_bf16, native_cosine=agreement, sources=hook.sources, scores=scores, timings=timings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("dino", "ettin"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--fa4-source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int)
    parser.add_argument("--quality-size", type=int)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--keep-bf16", type=int, nargs="+", default=[])
    parser.add_argument("--quality-only", action="store_true")
    args = parser.parse_args()
    args.rtx_source = Path(__file__).resolve().parents[1]
    if args.quality_size is None:
        args.quality_size = 512 if args.model == "dino" else 2048
    if args.quality_size < 512 or args.quality_size % 16:
        parser.error("quality size must be a multiple of 16 of at least 512")
    if args.samples is None:
        args.samples = 1024 if args.model == "dino" else 96
    if args.model != "dino" and (args.keep_bf16 or args.calibrate):
        parser.error("selective precision and calibration are for DINOv3")
    if not set(args.keep_bf16) <= set(range(12)):
        parser.error("DINOv3 layer index out of range")
    if args.output.exists() or args.samples < 8:
        parser.error("provide a new output path and at least eight samples")
    with torch.cuda.stream(torch.cuda.Stream()):
        result = run(args)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
