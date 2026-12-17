"""Frozen TinyLlama inference. Replace only the attention call after HF RoPE."""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from benchmarks.bench_rtx_fa4 import backend_api
from benchmarks.bench_attention import ORDERS, aggregate, paired_round
from rtx import flash_attention
from rtx._qk_mxfp8_attention import _tma_forward
from rtx._qk_mxfp8_pv import mx_pv_forward, pack_mx_pv_value

MODEL = "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T"
REVISION = "59f6f375b26bde864a6ca194a9a3044570490064"
WIKI = "b08601e04326c79dfdd32d625aee71d232d685c3"
SHA256 = {
    "model.safetensors": "9dc1c1a8c6b29e153dea7aaf2ed6c4d242163489add0e7c14c23889745437be4",
    "test.parquet": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
    "config.json": "7ef24df4204405995b8a3936355171b0d80f64fc3bc0ca5991158eaa5c75de50",
    "tokenizer.json": "bcd04f0eadf90287bd26e1a183ac487d8a141b09b06aecb7725bbdd343640f2e",
}
BACKENDS = ("fa2", "fa4", "rtx", "mx")


@functools.lru_cache(maxsize=256)
def offsets(batch, length, device):
    return torch.arange(batch + 1, device=device, dtype=torch.int32) * length


def pack(x):
    b, n, h, d = x.shape
    return pack_mx_pv_value(x.contiguous().view(b * n, h, d), offsets(b, n, x.device), n)


class Prefix:
    """B=1. Keep completed 32-token tiles and refresh only the unfinished tile."""

    def __init__(self, limit):
        self.limit = limit
        self.entries = {}

    def update(self, layer, k, v, nq):
        b, n = k.shape[:2]
        if b != 1 or n > self.limit or nq not in (1, n):
            raise ValueError("expected one unpadded prefill or a single-token append")
        if nq == n:
            start = 0
        else:
            prev, buffers = self.entries[layer]
            if prev != n - 1:
                raise ValueError("discontinuous prefix")
            start = (prev // 32) * 32
        parts = (*pack(k[:, start:]), *pack(v[:, start:]))
        if not start and nq == n:
            buffers = [t.new_empty((self.limit, *t.shape[1:])) for t in parts]
        for buf, tile in zip(buffers, parts, strict=True):
            buf[start:n].copy_(tile)
        self.entries[layer] = n, buffers
        return [x[:n] for x in buffers]


class Attention:
    def __init__(self, args):
        self.keep = set(args.keep_bf16)
        self.calls = {}
        self.sources = {}
        for name in args.backends:
            if name not in ("mx", "qk", "prompt_mx"):
                self.calls[name], info = backend_api(name, args)
                self.sources[name] = {k: v for k, v in info.items() if k != "module"}
        self.prefix = None
        self.name = "fa2"
        self.count = 0

    def __call__(self, module, query, key, value, attention_mask, *, scaling, dropout, **kwargs):
        if attention_mask is not None or dropout or module.training:
            raise ValueError("expected unpadded causal inference without dropout")
        self.count += 1
        q, k, v = (t.transpose(1, 2) for t in (query, key, value))
        b, nq, h, d = q.shape
        nk = k.size(1)
        if (h, k.size(2), d) != (32, 4, 64) or nq not in (nk, 1):
            raise ValueError("unexpected TinyLlama attention layout")
        # A single appended query sees the complete KV prefix, including itself.
        if self.name == "prompt_mx":
            if nq == 1:
                return self.calls["fa2"](q, k, v, causal=False, scale=scaling), None
            if module.layer_idx in self.keep:
                return self.calls["fa2"](q, k, v, causal=True, scale=scaling), None
            return flash_attention(q, k, v, causal=True, scale=scaling, inference_precision="mxfp8"), None
        if self.name in self.calls:
            return self.calls[self.name](q, k, v, causal=nq != 1, scale=scaling), None
        qd, qs = pack(q)
        if self.name == "qk":
            kd, ks = pack(k)
            cu = offsets(b, nq, q.device)
            out = _tma_forward(qd.view(torch.uint8), qs, kd.view(torch.uint8), ks,
                               v.contiguous().flatten(0, 1), cu, cu, nq, scaling, False)[0]
            return out.view(b, nq, h, d), None
        if self.prefix is None:
            kd, ks = pack(k)
            vd, vs = pack(v)
        else:
            kd, ks, vd, vs = self.prefix.update(module.layer_idx, k, v, nq)
        out = mx_pv_forward(qd.view(torch.uint8), qs, kd.view(torch.uint8), ks, v,
                            offsets(b, nq, q.device), offsets(b, nk, q.device), nq, nk, scaling,
                            packed_v=(vd, vs), causal=nq != 1, paired=True)[0]
        return out.view(b, nq, h, d), None


def metrics(logits, ref, targets):
    logp, base = (x.float().log_softmax(-1) for x in (logits, ref))
    pred = logp.argmax(-1)
    return torch.stack((-logp.gather(-1, targets.unsqueeze(-1)).sum(), (pred == targets).sum(),
                        (pred == base.argmax(-1)).sum(), (base.exp() * (base - logp)).sum()))


def summarize(rows, names):
    data = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(data).all():
        raise FloatingPointError("nonfinite inference")
    count = data[:, 0].sum()
    draws = np.random.default_rng(841).integers(0, len(data), (5000, len(data)))
    report = {}
    for i, name in enumerate(names):
        nll, hits, same, kl = data[:, i * 4 + 1:i * 4 + 5].sum(axis=0) / count
        delta = (data[:, i * 4 + 1] - data[:, 1])[draws].sum(1) / data[:, 0][draws].sum(1)
        report[name] = dict(ppl=math.exp(nll), nll=nll, top1=hits, agreement=same, kl=kl,
                            relative_ppl_interval=np.expm1(np.quantile(delta, [.025, .975])).tolist())
    return dict(targets=int(count), metrics=report, rows=data.tolist())


def decode(model, attn, text, prefix, steps):
    attn.prefix = Prefix(2048) if attn.name == "mx" else None
    cache = model(text[:, :prefix], use_cache=True, logits_to_keep=1).past_key_values
    logits = []
    for pos in range(prefix, prefix + steps):
        out = model(text[:, pos:pos + 1], use_cache=True, past_key_values=cache, logits_to_keep=1)
        cache = out.past_key_values
        logits.append(out.logits)
    attn.prefix = None
    return torch.cat(logits, 1)


def score(model, attn, ids, args):
    rows = []
    incremental = args.mode == "decode"
    if incremental:
        # Uniformly spaced complete windows across the test split, short and long prompts.
        starts = np.linspace(0, ids.size(1) - 2049, num=args.windows or 48, dtype=int)
    else:
        starts = range(0, ids.size(1) - 1, 2048)
        if args.windows:
            starts = starts[:args.windows]
    for j, start in enumerate(starts):
        seq = ids[:, start:start + 2049]
        prefix = (255, 1023, 1983)[j % 3]
        targets = seq[:, prefix + 1:prefix + 65] if incremental else seq[:, 1:]
        row = []
        for name in args.backends:
            attn.name = name
            attn.count = 0
            if incremental:
                logits = decode(model, attn, seq, prefix, 64)
            else:
                logits = model(seq[:, :-1], use_cache=False).logits
            if attn.count != (65 if incremental else 1) * len(model.model.layers):
                raise RuntimeError("attention skipped")
            if not row:
                ref = logits
            row.append(metrics(logits, ref, targets))
        rows.append([targets.numel(), *torch.cat(row).tolist()])
        if j == 0 or (j + 1) % 16 == 0:
            print("windows", j + 1, "/", len(starts), flush=True)
    return summarize(rows, args.backends)


def calibrate(model, attn, args):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.folder / "tokenizer.json"))
    batch = next(pq.ParquetFile(args.calibration_corpus).iter_batches(columns=["text"], batch_size=64))
    tokens = tokenizer.encode("\n\n".join(batch.column(0).to_pylist())).ids
    ids = torch.tensor(tokens[:4096], device="cuda").reshape(2, 2048)
    base = model(ids, use_cache=False).logits.float().log_softmax(-1)
    attn.name = "prompt_mx"

    def kl(keep):
        attn.keep = set(keep)
        logp = model(ids, use_cache=False).logits.float().log_softmax(-1)
        return (base.exp() * (base - logp)).sum(-1).mean().item()

    layers = set(range(22))
    singles = [kl(layers - {i}) for i in range(22)]
    order = sorted(layers, key=lambda i: -singles[i])
    return dict(single_mx_kl=singles, order=order, candidates=[
        dict(bf16=order[:n], kl=kl(order[:n])) for n in (0, 1, 2, 3, 4)
    ])


def check_cache():
    # Exercise a partial first tile, completed tiles, and multiple rollovers.
    cache = Prefix(160)
    torch.manual_seed(393)
    k, v = torch.randn(2, 1, 160, 4, 64, dtype=torch.bfloat16, device="cuda")
    for n in range(61, 132):
        k1, v1 = k[:, :n], v[:, :n]
        actual = cache.update(0, k1, v1, n if n == 61 else 1)
        expected = (*pack(k1), *pack(v1))
        for a, b in zip(actual, expected, strict=True):
            torch.testing.assert_close(a.view(torch.uint8), b.view(torch.uint8), atol=0, rtol=0)


def capture_step(model, attn, text, cached):
    """Capture one fixed input. For decode, replay the same append to a fixed prefix."""
    def prepare():
        if not cached:
            return dict(input_ids=text, logits_to_keep=1, use_cache=False)
        attn.prefix = Prefix(2048) if attn.name == "mx" else None
        cache = model(text[:, :-1], use_cache=True, logits_to_keep=1).past_key_values
        return dict(input_ids=text[:, -1:], logits_to_keep=1, past_key_values=cache, use_cache=True)

    for _ in range(3):
        ref = model(**prepare()).logits.clone()
    inputs = prepare()
    # DynamicCache replaces its layer tensors during append. The graph still
    # reads the old tensors, including the MX prefix allocated outside capture.
    keep = [attn.prefix]
    if cached:
        keep.extend((layer.keys, layer.values) for layer in inputs["past_key_values"].layers)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        output = model(**inputs)
    graph.replay()
    torch.testing.assert_close(output.logits, ref, atol=0, rtol=0)
    attn.prefix = None
    # Hold references to captured cache tensors throughout the replay loop.
    return graph, inputs, output, keep


def paired_times(a, b, reps):
    rounds = []
    for index, order in enumerate(ORDERS):
        if index:
            time.sleep(4)
        rounds.append(paired_round(a, b, order, reps))
    return dict(**aggregate(rounds), replays=reps)


def timing(model, attn, ids, args):
    candidate = "prompt_mx" if "prompt_mx" in args.backends else "mx"
    if candidate not in args.backends:
        raise ValueError("timing requires MXFP8")
    results = []
    for batch, length, cached in ((1, 512, False), (1, 2048, False), (4, 2048, False), (1, 1984, True)):
        text = ids[:, :batch * length].reshape(batch, length)
        attn.name = candidate
        right = capture_step(model, attn, text, cached)
        for name in args.backends:
            if name == candidate:
                continue
            attn.name = name
            left = capture_step(model, attn, text, cached)
            result = paired_times(left[0], right[0], 32 if cached else (4 if batch == 4 else 8))
            print(batch, length, cached, name, result["speedup"], flush=True)
            results.append(dict(batch=batch, length=length, cached=cached, baseline=name, **result))
            del left
        del right
    return dict(timings=results)


def read_data(folder):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    for name, digest in SHA256.items():
        with (folder / name).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                raise ValueError(f"unexpected file digest for {name}")
    docs = pq.read_table(folder / "test.parquet", columns=["text"])["text"].to_pylist()
    ids = Tokenizer.from_file(str(folder / "tokenizer.json")).encode("\n\n".join(docs)).ids
    if len(ids) != 341469 or ids[0] != 1:
        raise ValueError("unexpected test tokens")
    return torch.tensor([ids], device="cuda")


@torch.no_grad()
def run(args):
    import transformers
    import triton
    from transformers import AttentionInterface, LlamaForCausalLM

    if args.backends[0] != "fa2" or len(set(args.backends)) != len(args.backends):
        raise ValueError("first backend must be native Torch FA2 and all must be distinct")
    ids = read_data(args.folder)
    model = LlamaForCausalLM.from_pretrained(args.folder, local_files_only=True, use_safetensors=True,
                                             dtype=torch.bfloat16, attn_implementation="sdpa").eval().cuda()
    attn = Attention(args)
    AttentionInterface.register("tiny_eval", attn)
    check_cache()
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        if torch.nn.attention.current_flash_attention_impl() is not None:
            raise RuntimeError("FlashAttention override installed")
        # A matching HF SDPA call also checks the hook's head order, mask and RoPE.
        sample = ids[:, :257]
        hf = model(sample, use_cache=False).logits
        model.config._attn_implementation = "tiny_eval"
        fa = model(sample, use_cache=False).logits
        if attn.count != 22:
            raise RuntimeError("did not replace attention in all 22 layers")
        torch.testing.assert_close(fa, hf, rtol=0, atol=0)
        print("matched native HF logits and KV repacking", flush=True)
        if args.calibration_corpus:
            result = calibrate(model, attn, args)
        else:
            result = timing(model, attn, ids, args) if args.mode == "time" else score(model, attn, ids, args)
    report = dict(model=MODEL, revision=REVISION, wikitext=WIKI, parameters=sum(p.numel() for p in model.parameters()),
                  mode=args.mode, backends=args.backends, sources=attn.sources, keep_bf16=args.keep_bf16,
                  gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), transformers=transformers.__version__,
                  triton=triton.__version__, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  tokens_sha256=hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest(), **result)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(report.get("metrics", "done"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--rtx-source", type=Path, default=Path.cwd())
    parser.add_argument("--fa4-source", type=Path)
    parser.add_argument("--backends", choices=(*BACKENDS, "qk", "prompt_mx"), nargs="+", default=BACKENDS)
    parser.add_argument("--mode", choices=("quality", "decode", "time"), default="quality")
    parser.add_argument("--calibration-corpus", type=Path)
    parser.add_argument("--keep-bf16", type=int, nargs="+", default=[])
    parser.add_argument("--windows", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.keep_bf16 or args.calibration_corpus) and "prompt_mx" not in args.backends:
        parser.error("layer selection requires prompt_mx")
    if not set(args.keep_bf16) <= set(range(22)):
        parser.error("TinyLlama layer index out of range")
    if "qk" in args.backends and args.mode != "quality":
        parser.error("QK ablation is for full sequence scoring only")
    if args.output.exists() or args.windows < 0:
        parser.error("expected new output path and nonnegative window limit")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)
