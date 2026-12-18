"""Matched packed graph calls and eager prefix vs append at fixed weights."""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

import rtx
from .bench_saved_activations import ORDERS
from .profile_transformer_stack import PACKS, paired, positions


def _layer(d, hk=8, causal=False):
    return rtx.MXFP8Attention(1024, head_dim=d, num_kv_heads=hk, causal=causal, device="cuda",
                               config=rtx.MXFP8AttentionConfig(
                                   qkv_projection="combined", output_storage="mxfp8")).eval()


def _error(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


def _capture(fn):
    for _ in range(4):
        fn()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        out = fn()
    g.replay()
    return g, out


def _cost(fn):
    fn()
    samples = []
    for _ in range(12):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = fn()
        torch.cuda.synchronize()
        samples.append(1000 * (time.perf_counter() - start))
        del result
    return statistics.median(samples)


def packed(cross):
    layer = _layer(64)
    p = layer.prepare_inference()
    lengths = [128] * 16 if cross else PACKS["images"]
    x = torch.randn(sum(lengths), 1024, device="cuda", dtype=torch.bfloat16)
    sin, cos, cu, bound = positions(lengths, 64)
    kw = dict(sin=sin, cos=cos, cu_seqlens=cu, max_seqlen=bound)
    memory = cache = None
    extra = {}
    meta = dict(query=lengths, snapshot_host_ms=_cost(layer.prepare_inference))
    if cross:
        lengths_k = PACKS["images"]
        memory = torch.randn(sum(lengths_k), 1024, device="cuda", dtype=torch.bfloat16)
        sk, ck, cuk, bk = positions(lengths_k, 64)
        extra = dict(sin_k=sk, cos_k=ck, cu_seqlens_k=cuk, max_seqlen_k=bk)

        def prepare():
            return p.prepare_memory(memory, sin=sk, cos=ck, cu_seqlens=cuk, max_seqlen=bk)

        cache = prepare()
        meta.update(memory=lengths_k, cache_bytes=sum(t.nbytes for t in cache.kv) + cache.cu.nbytes,
                    memory_host_ms=_cost(prepare))
    a, reference = _capture(lambda: layer(x, memory, **kw, **extra))
    b, result = _capture(lambda: p(x, cache, **kw))
    meta["relative_l2"] = _error(result, reference)
    if not meta["relative_l2"] < .003:
        raise ValueError(meta)
    return paired(a.replay, b.replay, meta)


def decode(batch=4, length=2048, steps=16):
    p = _layer(128, 2, True).prepare_inference()
    total = length + steps
    x = torch.randn(batch, total, 1024, device="cuda", dtype=torch.bfloat16)
    sin, cos, _, _ = positions([total] * batch, 128)
    data = (x, sin.view(batch, total, 64), cos.view(batch, total, 64))
    prompt, s, c = (a[:, :length].contiguous() for a in data)
    tokens = [tuple(a[:, i].contiguous() for a in data) for i in range(length, total)]
    prefixes = [tuple(a[:, :i].flatten(0, 1).contiguous() for a in data)
                for i in range(length+1, total+1)]
    offsets = [torch.arange(batch+1, device="cuda", dtype=torch.int32) * i
               for i in range(length+1, total+1)]

    def start():
        return p.prefill(prompt, sin=s, cos=c, capacity=total)

    def run(arm):
        cache = start()[1] if arm == "B" else None
        torch.cuda.synchronize()
        before = time.perf_counter()
        outputs = []
        for idx in range(steps):
            if arm == "A":
                x, sin, cos = prefixes[idx]
                y = p(x, sin=sin, cos=cos, cu_seqlens=offsets[idx], max_seqlen=length+idx+1)
                outputs.append(y.view(batch, -1, 1024)[:, -1].clone())
            else:
                x, sin, cos = tokens[idx]
                outputs.append(p.decode(x, cache, sin=sin, cos=cos))
        torch.cuda.synchronize()
        return (time.perf_counter() - before) * 1000 / steps, outputs

    refs = run("A")[1]
    errors = [_error(x, ref) for x, ref in zip(run("B")[1], refs)]
    if not max(errors) < .125:
        raise ValueError(errors)
    groups = []
    for i, order in enumerate(ORDERS):
        if i:
            time.sleep(4)
        group = dict(order=order, A=[], B=[])
        for arm in order:
            group[arm].append(run(arm)[0])
        groups.append(group)
    med = statistics.median
    return dict(batch=batch, length=length, steps=steps, prefill_host_ms=_cost(start),
                relative_l2=errors, groups=groups, clock="synchronized wall ms per batch step", gap_s=4,
                summary=dict(median_ms={k: med(v for g in groups for v in g[k]) for k in ("A", "B")},
                             speedup_a_over_b=1/med(med(g["B"]) / med(g["A"]) for g in groups)))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(1783)
    result = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, seed=1783)
    with torch.cuda.stream(torch.cuda.Stream()):
        for name, fn in (("self", lambda: packed(False)), ("cross", lambda: packed(True)), ("decode", decode)):
            result[name] = fn()
            print(name, result[name]["summary"], flush=True)
            args.output.write_text(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
