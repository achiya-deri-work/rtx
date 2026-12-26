"""Cold tuning and restarted graph replay for trained dense and routed masked prediction."""

import argparse
import json
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from types import MethodType

import torch
from torch import nn

import rtx
from rtx._routing_sequence import pooled_route

from . import qualify_trained_prefill as prefill
from . import snapshot_masked_e32 as saved
from .e32_masked import IGNORE, MASK
from .trained_eden_inference import winners

base = prefill.base


def windows(held, shape):
    """Preserve mask locations, including prefixes with different target counts."""
    b, t = shape
    x, y = (
        z.flatten(0, 1)[:, :t].reshape(-1, b, t).contiguous() for z in held.unbind(1)
    )
    assert torch.equal(x == MASK, y != IGNORE)
    return x, y


def _route(router, x, *, cu_seqlens=None):
    if cu_seqlens is not None:
        raise ValueError("Expected a fixed-length pool")
    return pooled_route(router, x, router.sample_length)


def configure(net, mode, shape):
    b, t = shape
    for layer in net.layers:
        bank = layer.mlp
        if mode == "bf16":
            bank.pool = b * t
            bank.sinkhorn_length = t
        else:
            owner = bank.moe if mode == "nv" else bank
            owner.router.sample_length = t


def prepare(session, model, mode, cache):
    if mode == "bf16":
        net = deepcopy(model)
        for layer in net.layers:
            layer.mlp.mode = "bf16"
            for role in ("qkv_proj", "out_proj"):
                w = getattr(layer.self_attn, role).weight
                proj = nn.Linear(
                    w.shape[1], w.shape[0], bias=False, device="meta", dtype=w.dtype
                )
                proj.weight = w
                setattr(layer.self_attn, role, proj)
            # BF16 inference needs no optimizer maxima.
            if layer.mlp.publish:
                del layer.mlp.gu_peak, layer.mlp.down_peak
        return net.eval()
    net = base.study.prepare(session, model, mode, cache)
    for layer in net.layers:
        owner = layer.mlp.moe if mode == "nv" else layer.mlp
        owner.router.forward = MethodType(_route, owner.router)
        assert layer.self_attn.qk_norm is not None and not layer.self_attn.causal
        assert (
            layer.self_attn.rope.cos.dtype
            == layer.self_attn.rope.sin.dtype
            == torch.float32
        )
        assert not list(layer.self_attn.qkv_proj.parameters())
        assert not list(layer.self_attn.out_proj.parameters())
    return net


def score(fn, x, y):
    loss = x.new_zeros((), dtype=torch.float64)
    correct = x.new_zeros(())
    for batch, target in zip(x, y, strict=True):
        logits = fn(batch)[..., :MASK].float().flatten(0, 1)
        loss += nn.functional.cross_entropy(
            logits, target.flatten(), ignore_index=IGNORE, reduction="none"
        ).sum(dtype=torch.float64)
        correct += (logits.argmax(-1) == target.flatten()).sum()
    count = int((y != IGNORE).sum())
    result = {
        "loss": float(loss / count),
        "accuracy": float(correct / count),
        "targets": count,
    }
    assert 0 < result["loss"] < float("inf") and 0 <= result["accuracy"] <= 1
    return result


def capture(net, x, y):
    torch.compiler.reset()
    buf = x[0].clone()
    fn = torch.compile(
        net, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )
    first, seconds = base.elapsed(lambda: fn(buf))
    eager = net(buf)
    error = float((first.float() - eager.float()).norm() / eager.float().norm())
    assert error < 0.4 and not torch.equal(first, fn(x[1]))
    fn(buf)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        out = fn(buf)
    captured = graph, buf, out, fn
    rows = [x[i * len(x) // base.profile.REPS] for i in range(base.profile.REPS)]
    hashes = [base.signature(v) for v in rows]
    assert len(set(hashes)) == len(rows)
    result = score(fn, x, y)
    result.update(
        inputs=hashes,
        cycle=prefill.check_cycle(captured, rows),
        compile_s=seconds,
        eager_relative_l2=error,
    )
    return prefill.Cycle(captured, rows), captured, result


def measure(nets, held, reverse, *, routed=True, shapes=prefill.SHAPES):
    cases, checks, keep = {}, {}, {}
    for shape in shapes:
        n = shape[0] * shape[1]
        x, y = windows(held, shape)
        cases[n], checks[n], keep[n] = {}, {"scores": {}}, {}
        for mode, net in nets.items():
            if routed:
                configure(net, mode, shape)
            cycle, captured, info = capture(net, x, y)
            cases[n][mode] = (cycle,)
            hashes = info.pop("inputs")
            assert checks[n].setdefault("inputs", hashes) == hashes
            checks[n]["scores"][mode] = info
            keep[n][mode] = captured
            print("checked", n, mode, info["loss"], info["accuracy"], flush=True)
    timings = base.profile.timed(cases, reverse)
    for n, group in cases.items():
        for mode, (cycle,) in group.items():
            assert cycle.index == 0
            h = sha256()
            for _ in cycle.rows:
                cycle.replay()
                h.update(base.signature(keep[n][mode][2]).encode())
            assert h.hexdigest() == checks[n]["scores"][mode]["cycle"]
    return {
        "timings": timings,
        "captures": checks,
        "orders": base.profile.ORDERS,
        "gap": 4,
        "replays": base.profile.REPS,
    }


def run(a):
    old = json.loads(a.reload.read_text()) if a.reload else None
    before = base.profile.ev.cache_signature(a.cache)
    if (old is None and (before or winners(a.cache))) or (
        old and before != old["observations"]
    ):
        raise ValueError("Expected an empty cold cache or an exact restart")
    width = getattr(a, "dense", None)
    stack_opt = getattr(a, "stack_opt", None)
    if stack_opt and not width:
        raise ValueError("--stack-opt requires a dense encoder checkpoint")
    shapes = prefill.SHAPES
    if width:
        from . import dense_prefill_mx, snapshot_masked_dense

        model, held, meta = snapshot_masked_dense.restore(
            width, a.seed, a.checkpoint, stack_opt=stack_opt
        )
        make = dense_prefill_mx.prepare
        evidence = snapshot_masked_dense.evidence
        source = snapshot_masked_dense.__file__
    elif getattr(a, "e128", False):
        from . import snapshot_masked_e128

        model, held, meta = snapshot_masked_e128.restore(a.board, a.seed, a.checkpoint)
        shapes = (*shapes, (64, 512))
        meta["router"] = json.loads(json.dumps(base.configure(model, True)))
        make, evidence, source = prepare, base.evidence, snapshot_masked_e128.__file__
    else:
        model, held, meta = saved.restore(a.board, a.seed, a.checkpoint)
        make, evidence, source = prepare, base.evidence, saved.__file__
    h = sha256(prefill.signature("dense" if width else "e128").encode())
    for path in (
        __file__,
        source,
        "rtx/_routing_sequence.py",
        "rtx/routing.py",
        "benchmarks/compare_situ_published_model.py",
        "benchmarks/situ_h128_front.py",
    ):
        h.update(Path(path).read_bytes())
    doc = {
        "meta": meta,
        "source": h.hexdigest(),
        "policy": asdict(base.POLICY),
        "board": a.board,
        "modes": {},
    }
    if old:
        assert all(doc[k] == old[k] for k in ("meta", "source", "board"))
    a.cache.mkdir(parents=True, exist_ok=True)
    nets = {}
    with rtx.inference(
        cache_dir=a.cache,
        policy=base.POLICY,
        tune_inline_situ=True,
        tune_shared_input=True,
    ) as session:
        for name in base.MODES[::-1] if a.board else base.MODES:
            net, prep = base.elapsed(
                lambda mode=name: make(session, model, mode, a.cache)
            )
            nets[name] = net
            record = {"prep_s": prep, "bytes": base.memory(net), "calls": {}}
            doc["modes"][name] = record
            for shape in shapes:
                if not width:
                    configure(net, name, shape)
                x, _ = windows(held, shape)
                n = shape[0] * shape[1]

                def call(net=net, x=x):
                    return net(x[0])

                y, first = base.elapsed(call)
                start = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                z, warm = base.elapsed(call)
                extra = torch.cuda.max_memory_allocated() - start
                assert y.equal(z) and torch.isfinite(y).all()
                entry = {
                    "hash": base.signature(y),
                    "first_s": first,
                    "warm_s": warm,
                    "extra_bytes": extra,
                }
                record["calls"][str(n)] = entry
                if old:
                    assert old["modes"][name]["calls"][str(n)]["hash"] == entry["hash"]
                print("ready", name, n, first, flush=True)
            record["plans"] = evidence(net, name, shapes=shapes)
            if old:
                assert record["bytes"] == old["modes"][name]["bytes"]
                assert (
                    json.loads(json.dumps(record["plans"]))
                    == old["modes"][name]["plans"]
                )
        doc["observations"] = base.profile.ev.cache_signature(a.cache)
        doc["winners"] = json.loads(json.dumps(winners(a.cache)))
        assert doc["observations"] and doc["winners"]
        if old:
            assert doc["observations"] == before and doc["winners"] == old["winners"]
            doc.update(
                measure(nets, held, bool(a.board), routed=not width, shapes=shapes)
            )
            assert before == base.profile.ev.cache_signature(a.cache)
            assert doc["winners"] == json.loads(json.dumps(winners(a.cache)))
            doc["cold_hash"] = sha256(a.reload.read_bytes()).hexdigest()
    with a.out.open("x") as f:
        json.dump(doc, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("seed", type=int, choices=saved.SEEDS)
    p.add_argument("--stack-opt", choices=("adamw", "muon"))
    for name in ("checkpoint", "cache", "out", "--reload"):
        p.add_argument(name, type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--dense", type=int, choices=(512, 1024))
    group.add_argument("--e128", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    saved.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()), torch.no_grad():
        run(args)
