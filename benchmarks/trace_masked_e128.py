"""Isolate O input, O weight and V weight derivatives on packed E128 training states."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from types import MethodType
from unittest.mock import patch

import numpy as np
import torch

from rtx.fp8 import mxfp8_linear

from . import snapshot_masked_e128 as archive
from .eden_gradient_split import _Value
from .masked_e32_gradients import Fork
from .masked_gradient_trace import STEPS, norm
from .situ_h128_rotary import DirectPair
from .tail_thorough import mx_linear

train, job = archive.train, archive.job
packed = train.packed
SWITCHES = {
    "vo": (True, True, True),
    "o_dx": (True, False, False),
    "o_dw": (False, True, False),
    "v_dw": (False, False, True),
    "nv": (False, False, False),
}


class VWeight(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, flag):
        ctx.save_for_backward(flag)
        return w.view_as(w), w[1536:]

    @staticmethod
    def backward(ctx, original, other):
        (flag,) = ctx.saved_tensors
        return torch.cat(
            [original[:1536], torch.where(flag, other, original[1536:])]
        ), None


def attention(att, x):
    flags = att.switch
    norm_layer = att.qk_norm
    c, s = att.rope.values(x.shape[1])
    w, vw = VWeight.apply(att.qkv_proj.weight, flags[2])
    q, k, v = DirectPair.apply(
        x.flatten(0, 1),
        w,
        torch.stack((norm_layer.q_weight, norm_layer.k_weight)),
        c,
        s,
        (*att.qkv_proj.plan, getattr(att, "qk_tiles", 1)),
    )

    # The shadow V projection supplies dW only, independent of the QK packing.
    def mx(z, weight):
        return mxfp8_linear(
            z, weight, autotune=False, dynamic_config=att.f, backward_config=att.b
        )

    v = _Value.apply(v, mx(x.detach(), vw).view_as(v))
    y = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=False
    )
    a, other = Fork.apply(y.transpose(1, 2).reshape_as(x).contiguous(), flags[0])
    proj = att.out_proj
    w, mw = Fork.apply(proj.weight, flags[1])
    f, dx, dw, order = proj.plan
    native = job.direct_projection(a, w, fwd=f, dx=dx, dw=dw, parallel=order)
    return _Value.apply(native, mx(other, mw))


def route(bank, z):
    ids, weights, inv = job.SparseSiTU.route(bank, z)
    bank.observed_ids.copy_(ids.detach())
    bank.observed_weights.copy_(weights.detach())
    return ids, weights, inv


def build(a, key):
    model = packed.test.old.build(a, key)
    assert key == "publish"
    model.switch = torch.zeros(3, device="cuda", dtype=torch.bool)
    for layer in model.layers:
        att, bank = layer.self_attn, layer.mlp
        assert att.forward.__func__ is train._packed_attention and not att.causal
        assert (
            att.qk_norm.eps == 1e-6
            and att.rope.cos.dtype == att.rope.sin.dtype == torch.float32
        )
        assert bank.sinkhorn_length == 512 and not getattr(
            att.out_proj, "neighbor_scales", False
        )
        att.switch = model.switch
        att.f, att.b = mx_linear(a.tuning["outmx"], 32768, 768, 768)
        att.forward = MethodType(attention, att)
        bank.observed_ids = torch.empty((128, 1024), device="cuda", dtype=torch.long)
        bank.observed_weights = torch.empty((128, 1024), device="cuda")
        bank.route = MethodType(route, bank)
    return model


def routes(arm):
    for layer in arm.model.layers:
        yield layer.mlp.observed_ids
        yield layer.mlp.observed_weights


def tensors(arm):
    yield from packed.test.state.named(arm).values()
    for _, w in arm.opt.writers:
        yield from w.layouts
    for p, *_ in (*arm.opt.ordinary, *arm.opt.embedded):
        yield p


@torch.no_grad()
def measure(arm, before):
    opt = arm.opt
    n = norm(arm)
    assert n.item() == arm.history[-1][2]
    clip = (1 / (n + 1e-6)).clamp(max=1)
    masters = {id(p): m for p, m, *_ in (*opt.ordinary, *opt.embedded)}
    moments = {id(p): v for p, _, v, _ in opt.embedded}
    fields = {}
    for layer in arm.model.layers:
        att = layer.self_attn
        for p, parts in ((att.qkv_proj.weight, 36), (att.out_proj.weight, 1)):
            m = masters[id(p)]
            g = p.grad.float()
            clipped = g * clip
            data = {
                "raw": g,
                "clipped": clipped,
                "update": m - before[id(m)],
                "visible": p.float() - before[id(p)].float(),
            }
            if opt.muon:
                v = moments[id(p)]
                data["look"] = clipped.lerp(v, 0.95).bfloat16().float()
            else:
                v = opt.adam.state[m]["exp_avg"]
            data["moment"] = v.clone()
            for key, t in data.items():
                fields.setdefault(key, []).append(t.view(parts, -1))
    return fields


def compare(a, b):
    result = []
    for field in a:
        rows = []
        for x, y in zip(a[field], b[field], strict=True):
            rows.append(torch.stack([z.square().sum(-1) for z in (x, y, x - y)], -1))
        result.append(torch.cat(rows).view(4, 37, 3))
    return torch.stack(result)


@torch.no_grad()
def replay(arm, ref, step):
    assert arm.cursor == step - 1
    rng = arm.rng.clone()
    saved = {id(t): t.clone() for t in tensors(arm)}
    results = {}
    readings = {}
    for key, flags in SWITCHES.items():
        if key != "vo":
            for t in tensors(arm):
                t.copy_(saved[id(t)])
            arm.rng = rng.clone()
            arm.cursor = arm.replay.count = step - 1
            arm.history.pop()
        arm.model.switch.copy_(torch.tensor(flags, device="cuda"))
        # Graph capture and backward were completed by the native warmup.
        assert arm.replay.graph is not None
        arm.advance(1)
        train.audit.check(arm)
        readings[key] = arm.history[-1]
        assert arm.history[-1][:2] == ref["history"]["B"][step - 1][:2]
        sample = measure(arm, saved)
        if key == "vo":
            decisions = [t.clone() for t in routes(arm)]
            end = arm.rng.clone()
        else:
            job.equal(decisions, routes(arm))
            assert torch.equal(arm.rng, end)
        results[key] = sample
    assert arm.history == ref["history"]["B"][:step]
    pairs = [("vo", k) for k in SWITCHES if k != "vo"] + [
        (k, "nv") for k in ("o_dx", "o_dw", "v_dw")
    ]
    data = torch.stack([compare(results[u], results[v]) for u, v in pairs])
    assert data.isfinite().all()
    return data.cpu().numpy(), readings, list(sample), pairs


def run(board, seed, out):
    a, ids, ref, meta = archive.inputs(board, seed)
    dest = out / f"{a.opt}{seed}.npz"
    if dest.exists():
        raise FileExistsError(dest)
    steps = [13] + [s for s in STEPS if s > 13]
    with packed.test.setup(a.opt), patch.object(job, "build", build):
        arm = packed.create(a, ids, "grouped")
        assert arm.init == ref["init"]
        assert arm.history == ref["history"]["B"][:12], (
            arm.history,
            ref["history"]["B"][:12],
        )
        records, logs = [], []
        for step in steps:
            while arm.cursor < step - 1:
                arm.advance(min(93, step - 1 - arm.cursor))
            data, values, fields, pairs = replay(arm, ref, step)
            records.append(data)
            logs.append(values)
            print("verified", a.opt, seed, step, flush=True)
        assert train.audit.measure(arm.fn, ids[a.steps :]) == meta["endpoints"][-1][1]
        assert all(t.isfinite().all() for t in packed.test.state.named(arm).values())
        meta.update(
            steps_sampled=steps,
            fields=fields,
            pairs=pairs,
            logs=logs,
            flags=SWITCHES,
            source=sha256(Path(__file__).read_bytes()).hexdigest(),
        )
        with dest.open("xb") as f:
            np.savez_compressed(
                f, data=np.stack(records), metadata=json.dumps(meta, allow_nan=False)
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=train.SEEDS)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train.control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        for seed in args.seeds:
            run(args.board, seed, args.out)
