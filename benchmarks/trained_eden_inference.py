"""Prepare and qualify frozen projections on the trained D512 Muon decoder."""

import argparse
import json
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import torch
from torch import nn

import rtx
from rtx.autotune.winners import list_runtime_winners
from rtx.experimental_eden_layers import EdenProjection, EdenSiTU

from . import probe_projection_updates as snap
from .profile_inference_session import elapsed

OUT = Path("docs/nvfp4_goal/trained_inference")
SHAPES = ((8, 512), (1, 512), (1, 128))
POLICY = rtx.AutotunePolicy.preset("extensive")


def load(root, seed, origin):
    args, ids = snap.saved.parameters(root, "mx", snap.saved.TOKENS)
    model, forward, meta = snap.model_for(args, seed, ids)
    state = snap.restore(root, origin, seed, 2800, model, meta)
    checked = snap.check_restored(root, state, model, forward, ids)
    model.eval()
    for layer in model.layers:
        layer.mlp = layer.mlp.source
        for name in ("qkv_proj", "out_proj"):
            w = getattr(layer.self_attn, name).weight
            standard = nn.Linear(
                w.shape[1], w.shape[0], bias=False, device="meta", dtype=w.dtype
            )
            standard.weight = w
            setattr(layer.self_attn, name, standard)
    if model.lm_head.weight is not model.embed_tokens.weight:
        raise ValueError("Expected tied embeddings")
    return (
        model.eval(),
        ids,
        {
            "origin": origin,
            "seed": seed,
            "step": 2800,
            "original": checked,
            "board": state["board"],
            "master": state["master_hash"],
            "source": state["source"],
            "tokens": state["tokens_hash"],
            "validation": meta["validation_hash"],
            "torch": str(torch.__version__),
        },
    )


def targets(model):
    for layer in model.layers:
        yield layer.self_attn.qkv_proj
        yield layer.self_attn.out_proj


def prepare(session, model, mode):
    src = deepcopy(model)
    if mode == "bf16":
        return src
    if mode not in ("nv", "mx", "linear_bf16"):
        raise ValueError(mode)
    for layer in src.layers:
        a = layer.self_attn
        if mode == "nv":
            a.qkv_proj = EdenProjection(a.qkv_proj.weight, gradient_policy="direct")
            a.out_proj = EdenProjection(a.out_proj.weight, gradient_policy="direct")
        mlp = layer.mlp
        layer.mlp = EdenSiTU(mlp.gate_up_proj.weight, mlp.down_proj.weight)
    opts = {}
    if mode == "mx":
        opts.update(
            config=rtx.MXFP8WeightOnlyConfig(),
            filter_fn=lambda m, name: name.endswith((".qkv_proj", ".out_proj")),
        )
    packed = session.prepare(src, **opts)
    if (
        packed.lm_head.weight is not packed.embed_tokens.weight
        or packed.lm_head.weight.data_ptr() == model.lm_head.weight.data_ptr()
    ):
        raise ValueError("Incorrect source isolation or embedding tie")
    if mode != "linear_bf16" and any(list(m.parameters()) for m in targets(packed)):
        raise ValueError("Expected all projections packed")
    return packed


def inputs(ids, shape, offset=0):
    b, t = shape
    return ids[snap.study.STEPS + offset, :b, :t].contiguous()


def memory(model):
    return sum(t.nbytes for t in (*model.parameters(), *model.buffers()))


def winners(cache):
    return sorted(
        (w["family"], w["config_id"], sha256(Path(w["path"]).read_bytes()).hexdigest())
        for w in list_runtime_winners(root=cache)
        if w["valid"]
    )


def signature(t):
    return sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def build(a):
    cache = a.cache
    cache.mkdir(parents=True, exist_ok=False)
    model, ids, meta = load(a.snapshots, 711 + a.shard, "base")
    doc = {"meta": meta, "policy": asdict(POLICY), "modes": {}}
    with rtx.inference(cache_dir=cache, policy=POLICY) as session:
        for mode in ("nv", "mx"):
            packed, prep = elapsed(lambda m=mode: prepare(session, model, m))
            rec = {"prepare_s": prep, "bytes": memory(packed), "calls": []}
            doc["modes"][mode] = rec
            for shape in SHAPES:
                x = inputs(ids, shape)
                y, first = elapsed(lambda p=packed, t=x: p(t))
                z, second = elapsed(lambda p=packed, t=x: p(t))
                if not y.equal(z) or not y.isfinite().all():
                    raise ValueError("Invalid repeated forward")
                entry = {
                    "shape": shape,
                    "first_s": first,
                    "second_s": second,
                    "hash": signature(y),
                }
                rec["calls"].append(entry)
                print(mode, entry, flush=True)
    doc["winners"] = winners(cache)
    with (a.out / f"setup{a.shard}.json").open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshots", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--shard", type=int, required=True, choices=(0, 1))
    p.add_argument("--out", type=Path, default=OUT)
    return p.parse_args()


if __name__ == "__main__":
    with snap.saved.recipe(), torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        build(arguments())
