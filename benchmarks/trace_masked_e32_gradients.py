"""Replay an E32 gradient switch from a common optimizer and routing state."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from . import masked_e32_gradients as study
from .masked_gradient_trace import STEPS, norm

KEYS = ("nv", "dw", "dx", *study.SITES)
FIELDS = ("raw", "clip", "moment", "look", "update", "visible")
SIZES = (24, 1, 2, 1, 64, 32, 1, 1)


def parameters(arm):
    for layer in arm.model.layers:
        bank = layer.mlp
        yield layer.self_attn.qkv_proj.weight
        yield layer.self_attn.out_proj.weight
        yield bank.shared_gate_up
        yield bank.shared_down
        yield bank.gate_up
        yield bank.down
        yield bank.router.projection_weight
        yield bank.router.expert_tokens


def pack(values):
    return tuple(torch.stack(values[i::8]).view(6, n, -1) for i, n in enumerate(SIZES))


def stats(ref, alt):
    rows = []
    for x, y in zip(ref, alt, strict=True):
        x, y = x.float(), y.float()
        d = y - x
        rows.append(torch.stack([v.square().sum(-1) for v in (x, y, d)], -1))
    return torch.cat(rows, 1)


@torch.no_grad()
def measure(arm, saved):
    opt = arm.opt
    n = norm(arm)
    assert n.item() == arm.history[-1][2]
    clip = (1 / (n + 1e-6)).clamp(max=1)
    ps = list(parameters(arm))
    master = {id(p): m for p, m, *_ in (*opt.ordinary, *opt.embedded, *opt.banks)}
    moment = {id(p): v for p, _, v, *_ in (*opt.embedded, *opt.banks)}
    moment.update({id(p): opt.adam.state[m]["exp_avg"] for p, m in opt.ordinary})
    before = {id(t): old for t, old in zip(study.state(arm), saved, strict=True)}
    raw = [p.grad for p in ps]
    grads = [g.float() * clip for g in raw]
    moms = [moment[id(p)] for p in ps]
    masters = [master[id(p)] for p in ps]
    result = {
        "raw": pack(raw),
        "clip": pack(grads),
        "moment": pack(moms),
        "update": pack([m - before[id(m)] for m in masters]),
        "visible": pack([p.float() - before[id(p)].float() for p in ps]),
    }
    if opt.muon:
        # The final two columns are AdamW router matrices and have no Nesterov stage.
        result["look"] = pack(
            [
                g.lerp(m, 0.95).bfloat16() if i % 8 < 6 else torch.zeros_like(g)
                for i, (g, m) in enumerate(zip(grads, moms, strict=True))
            ]
        )
    return result


def verify_routes(arm):
    ids, weights = tuple(study.routes(arm))[::2], tuple(study.routes(arm))[1::2]
    idx = torch.stack(ids)
    s = torch.stack(weights)
    assert s.isfinite().all() and s.min() >= 0
    assert idx.min() >= 0 and idx.max() < 8192
    assert (idx.sort(-1).values.diff(dim=-1) > 0).all()
    for batch in idx:
        assert (torch.bincount(batch.flatten(), minlength=8192) == 4).all()
    return [v.clone() for v in study.routes(arm)]


def trace(arm, a, ids, ref, meta):
    study.reset(arm, a, ids, ref)
    fields = [k for k in FIELDS if k != "look" or arm.opt.muon]
    records = []
    logs = []
    for step in STEPS:
        while arm.cursor < step - 1:
            arm.advance(min(93, step - 1 - arm.cursor))
        assert arm.history == ref["history"]["publish"][: step - 1], step
        rng = arm.rng.clone()
        saved = [v.detach().clone() for v in study.state(arm)]
        results = {}
        logs.append({})
        for key in ("all", *KEYS[1:], "nv"):
            study.restore(arm, saved, step - 1, rng)
            study.select(arm, key)
            arm.advance(1)
            observed = arm.history[-1]
            assert observed[:2] == ref["history"]["publish"][step - 1][:2], (
                key,
                step,
                observed,
            )
            logs[-1][key] = observed
            current = measure(arm, saved)
            if key == "all":
                target = current
                assignments = verify_routes(arm)
                next_rng = arm.rng.clone()
                continue
            study.job.equal(assignments, study.routes(arm))
            assert torch.equal(arm.rng, next_rng)
            results[key] = torch.stack([stats(target[f], current[f]) for f in fields])
        assert arm.history == ref["history"]["publish"][:step], (
            step,
            observed,
            ref["history"]["publish"][step - 1],
        )
        result = torch.stack([results[k] for k in KEYS])
        assert torch.isfinite(result).all()
        records.append(result.cpu().numpy())
        del saved, current, target, results
        if step in (1, 64, 384, 1500):
            print("matched", a.opt, a.seed, step, flush=True)
    assert arm.check(ids[a.steps :]) == ref["checks"][-1]["validation"]["publish"]
    assert torch.stack([t.isfinite().all() for t in study.state(arm)]).all()
    return np.stack(records), {
        "meta": meta,
        "fields": fields,
        "keys": KEYS,
        "steps": STEPS,
        "logs": logs,
        "source": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(Path, (__file__, study.__file__))
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=[0, 1])
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=study.archive.SEEDS)
    args = p.parse_args()
    study.setup()
    args.out.mkdir(parents=True, exist_ok=True)
    arm = None
    with torch.cuda.stream(torch.cuda.Stream()):
        for seed in args.seeds:
            a, ids, ref, meta = study.archive.inputs(args.board, seed)
            dest = args.out / f"{a.opt}{seed}.npz"
            if dest.exists():
                raise FileExistsError(dest)
            if arm is None:
                arm = study.make(a, ids, ref)
            data, info = trace(arm, a, ids, ref, meta)
            with dest.open("xb") as stream:
                np.savez_compressed(
                    stream, metadata=json.dumps(info, allow_nan=False), data=data
                )
