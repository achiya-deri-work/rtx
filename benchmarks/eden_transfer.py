"""Tune and check frozen inference snapshots of the 600-update decoders."""

import argparse
import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

import rtx
from rtx.experimental_eden_layers import EdenProjection, EdenSiTU

from . import save_eden_transfer as saved
from . import trained_eden_inference as exp
from .eden_sparse import SparseSiTU

SHAPES = ((16, 512), (1, 512), (1, 128))


class FlatPool(nn.Module):
    """The training model uses one pool over all batch elements."""

    def __init__(self, source):
        super().__init__()
        e, d, h = source.down.shape
        if source.fixed_weight_scale or not source.square:
            raise ValueError("Expected square weights with a dynamic outer scale")
        m = rtx.BalancedMoE(
            d,
            e,
            h,
            top_k=source.router.top_k,
            shared_hidden_features=source.shared_down.shape[1],
            num_shared_experts=1,
            backend="nvfp4_situ_eden",
            situ_route_gradient="hidden",
            situ_rotation_size=16,
            situ_square_weights=True,
            autotune="off",
            router_options={"config": source.router.config},
            device=source.down.device,
        )
        m.router = source.router
        for dst, src in (
            (m.gate_up, source.gate_up),
            (m.down, source.down),
            (m.shared_gate_up[0], source.shared_gate_up),
            (m.shared_down[0], source.shared_down),
        ):
            dst.weight.copy_(src)
            if not dst.weight.equal(src):
                raise ValueError("Weight layout changed")
        self.moe = m

    def forward(self, x):
        return self.moe(x.view(-1, x.shape[-1])).view_as(x)


@torch.inference_mode(False)
@torch.no_grad()
def prepare(session, model, mode):
    if mode not in ("bf16", "nv", "mx", "linear_bf16"):
        raise ValueError(mode)
    src = deepcopy(model)
    if mode == "bf16":
        for p in exp.targets(src):
            p.mode = "bf16"
        for layer in src.layers:
            layer.mlp.mode = "bf16"
        return src
    for layer in src.layers:
        for name in ("qkv_proj", "out_proj"):
            w = getattr(layer.self_attn, name).weight
            if mode == "nv":
                replacement = EdenProjection(w, gradient_policy="direct")
            else:
                replacement = nn.Linear(
                    w.shape[1], w.shape[0], bias=False, device="meta", dtype=w.dtype
                )
                replacement.weight = w
            setattr(layer.self_attn, name, replacement)
        mlp = layer.mlp
        if isinstance(mlp, SparseSiTU):
            layer.mlp = FlatPool(mlp)
        else:
            layer.mlp = EdenSiTU(
                mlp.source.gate_up_proj.weight, mlp.source.down_proj.weight
            )
    options = {}
    if mode == "mx":
        options.update(
            config=rtx.MXFP8WeightOnlyConfig(),
            filter_fn=lambda m, name: name.endswith((".qkv_proj", ".out_proj")),
        )
    packed = session.prepare(src.eval(), **options)
    if (
        packed.lm_head.weight is not packed.embed_tokens.weight
        or packed.lm_head.weight.data_ptr() == model.lm_head.weight.data_ptr()
    ):
        raise ValueError("Changed tie or source isolation")
    if mode != "linear_bf16" and any(list(m.parameters()) for m in exp.targets(packed)):
        raise ValueError("Missing packed projection")
    return packed


def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("storage", type=Path)
    p.add_argument("--shard", type=int, choices=(0, 1), required=True)
    p.add_argument("--out", type=Path, default=saved.OUT)
    a = p.parse_args()
    a.cache = a.storage / f"transfer-cache{a.shard}"
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return a


def inputs(ids, shape, offset=0):
    b, t = shape
    return ids[saved.matrix.STEPS + offset, :b, :t].contiguous()


def setup_path(a, name):
    return a.out / f"setup-{name}-{a.shard}.json"


def write(path, doc):
    with path.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)


def setup(a, name, seed):
    model, ids, _log, meta = saved.restore(a.out, a.storage, name, "muon", seed)
    doc = {"meta": meta, "policy": asdict(exp.POLICY), "modes": {}}
    with rtx.inference(cache_dir=a.cache, policy=exp.POLICY) as session:
        for mode in ("nv", "mx"):
            packed, prep = exp.elapsed(lambda m=mode: prepare(session, model, m))
            row = {"prepare_s": prep, "bytes": exp.memory(packed), "calls": []}
            doc["modes"][mode] = row
            for shape in SHAPES:
                t = inputs(ids, shape)

                def fn(p=packed, x=t):
                    return p(x)

                y, first = exp.elapsed(fn)
                z, second = exp.elapsed(fn)
                if not y.equal(z) or not y.isfinite().all():
                    raise ValueError("Invalid frozen replay")
                record = {
                    "shape": shape,
                    "first_s": first,
                    "second_s": second,
                    "hash": exp.signature(y),
                }
                print(name, mode, record, flush=True)
                row["calls"].append(record)
    doc["winners"] = exp.winners(a.cache)
    write(setup_path(a, name), doc)


if __name__ == "__main__":
    a = args()
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        for i in range(2):
            name = saved.NAMES[(i + a.shard) % 2]
            if not setup_path(a, name).exists():
                setup(a, name, 711 + i)
