"""Five-step Muon with independent Q, K, V heads on the paired D512 study."""

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import tail_directions as d
from . import tail_local_vjp as vjp
from . import tail_margins
from . import tail_precision as study

job = study.job
ARMS = ("sync_mx", "pre")
DEST = "head_muon"
base_optimizer = job.optimizer


def source():
    h = sha256(d.source().encode())
    for path in (__file__, vjp.__file__):
        h.update(Path(path).read_bytes())
    return h.hexdigest()


def heads(model, masters):
    opt = base_optimizer(model, masters)
    by_id = {id(p): m for p, m in zip(model.parameters(), masters, strict=True)}
    qkv = set()
    for layer in model.layers:
        a = layer.self_attn
        if (a.num_heads, a.head_dim, tuple(a.qkv_proj.weight.shape)) != (
            8,
            64,
            (1536, 512),
        ):
            raise ValueError("Expected eight 64-wide D512 heads")
        qkv.add(id(by_id[id(a.qkv_proj.weight)]))
    if (
        len(qkv) != len(model.layers)
        or opt.muon.state
        or len(opt.muon.param_groups) != 1
    ):
        raise ValueError("Expected a fresh optimizer and distinct projections")
    slices = []
    for master, views in opt.slices:
        if id(master) in qkv:
            qkv.remove(id(master))
            if len(views) != 3 or not master.is_contiguous():
                raise ValueError("Expected Q then K then V in contiguous rows")
            # The grouped optimizer applies the identical split to master.grad.
            views = [v.requires_grad_() for v in master.detach().chunk(24)]
        slices.append((master, views))
    if qkv:
        raise ValueError("Missing QKV master")
    opt.slices = slices
    opt.muon.param_groups[0]["params"] = [v for _, vs in slices for v in vs]
    return opt


def diagnostic_update(grad, moment, group, rows):
    """One hypothetical Nesterov direction without changing model or optimizer state."""
    if not group["nesterov"] or group["adjust_lr_fn"] != "match_rms_adamw":
        raise ValueError("Unexpected Muon recipe")
    mu = group["momentum"]
    g = grad.view(-1, rows, 512)
    m = moment.view_as(g)
    x = torch.lerp(g, torch.lerp(m, g, 1 - mu), mu)
    u = job.grouped.orthogonalize(x, group)
    return u.float().view(-1, 64, 512) * (0.2 * 512**0.5)


def compare(grads, moment, group):
    moment = moment.view(-1, 64, 512)

    def norm(x):
        return torch.linalg.vector_norm(x, dim=(1, 2))

    def error(x, ref):
        return norm(x - ref) / norm(ref)

    def cos(x, y):
        return (x * y).sum((1, 2)) / (norm(x) * norm(y))

    out = {"moment_norm": norm(moment)}
    ref = grads["bf16"].view_as(moment)
    for kind, rows in (("whole", 512), ("head", 64)):
        u = diagnostic_update(ref, moment, group, rows)
        out[kind + "_rms"] = norm(u) / (64 * 512) ** 0.5
        for mode in ("mx", "nv"):
            g = grads[mode].view_as(moment)
            out[mode + "_dw"] = error(g, ref)
            v = diagnostic_update(g, moment, group, rows)
            out[kind + "_" + mode + "_error"] = error(v, u)
            out[kind + "_" + mode + "_cosine"] = cos(v, u)
            out[kind + "_" + mode + "_rms"] = norm(v) / (64 * 512) ** 0.5
    result = torch.stack(list(out.values()), 1)
    if not result.isfinite().all():
        raise ValueError("Nonfinite diagnostic")
    return [dict(zip(out, vals, strict=True)) for vals in result.tolist()]


@torch.enable_grad()
def probe(model, opt, t):
    # One BF16 loss and global clip factor. Only QKV dW changes between products.
    study.common(model, True)
    captured = []

    def hook(module, args, out):
        captured.append((args[0].detach(), module.weight, out))

    handles = [
        layer.self_attn.qkv_proj.register_forward_hook(hook) for layer in model.layers
    ]
    try:
        loss, _ = job.metrics(model, t)
    finally:
        for h in handles:
            h.remove()
    params = list(model.parameters())
    gradients = torch.autograd.grad(loss, params + [z for _, _, z in captured])
    param_grads = gradients[: len(params)]
    ref = {id(p): g for p, g in zip(params, param_grads, strict=True)}
    clip = (
        1 / (torch.stack([g.float().norm() for g in param_grads]).norm() + 1e-6)
    ).clamp_max(1.0)
    moments = [
        torch.cat([opt.muon.state[v]["momentum_buffer"] for v in views])
        for _, views in opt.slices
        if len(views) == 24
    ]
    if len(captured) != len(moments) or len(captured) != len(model.layers):
        raise ValueError("Lost head state")
    rows = []
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.cuda.manual_seed(8261)
        for i, ((x, w, _), dy, m) in enumerate(
            zip(captured, gradients[len(params) :], moments, strict=True)
        ):
            if w is not model.layers[i].self_attn.qkv_proj.weight:
                raise ValueError("Unexpected projection order")
            grads = {mode: vjp.vjp(mode, x, w, dy)[1] for mode in ("bf16", "mx", "nv")}
            if not torch.equal(grads["bf16"], ref[id(w)]):
                raise ValueError("BF16 gradient mismatch")
            scaled = {k: g.float() * clip for k, g in grads.items()}
            for j, z in enumerate(compare(scaled, m, opt.muon.param_groups[0])):
                rows.append(dict(block=i + 1, part="QKV"[j // 8], head=j % 8, **z))
    return {"clip": float(clip), "rows": rows}


def path(root, arm, seed):
    return root / DEST / f"{arm}-{seed}.json"


def check(r, control):
    study.match(r, control)
    if (r["source"], r["head_source"], r["name"], r["rng"], r["records"][0]) != (
        job.source(),
        source(),
        control["name"],
        control["rng"],
        control["records"][0],
    ):
        raise ValueError("Changed recipe, starting model or stochastic stream")
    if r["final"] in (r["init"], control["final"]) or [
        v["step"] for v in r["records"]
    ] != list(range(0, 3001, 100)):
        raise ValueError("Missing or inactive optimizer intervention")
    keys = [(v["block"], v["part"], v["head"]) for v in r["diagnostic"]["rows"]]
    if keys != [(b, p, h) for b in range(1, 17) for p in "QKV" for h in range(8)]:
        raise ValueError("Missing per-head diagnostics")


def train(root, arm, seed, ids):
    control = study.read(root, arm, seed)
    if control["board"] != job.board():
        raise ValueError("Wrong GPU")
    dest = path(root, arm, seed)
    if dest.exists():
        check(json.loads(dest.read_text()), control)
        return
    state = []

    def make(model, masters):
        opt = heads(model, masters)
        state.extend([model, opt])
        return opt

    start = time.monotonic()
    with study.recipe(), patch.object(job, "optimizer", make):
        r = job.train(study.CONFIG, arm, seed, ids)
    r.update(head_source=source(), elapsed=time.monotonic() - start)
    model, opt = state
    r["diagnostic"] = probe(model, opt, ids[study.CONFIG.steps])
    if (
        job.digest(model.parameters()) != r["final"]
        or job.digest([torch.cuda.get_rng_state()]) != r["rng"]
    ):
        raise ValueError("Probe mutated training state")
    check(r, control)
    data = json.dumps(r, allow_nan=False, indent=2)
    with dest.open("x") as f:
        f.write(data + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=study.ROOT)
    parser.add_argument("--shard", type=int, choices=(0, 1), required=True)
    a = parser.parse_args()
    study.tail_grid.setup()
    tail_margins.check(a.root)
    (a.root / DEST).mkdir(exist_ok=True)
    with d.experiment(), torch.cuda.stream(torch.cuda.Stream()):
        ids = job.eden_matrix.make_ids(study.CONFIG, job.TOKENS, False)
        for i, seed in enumerate(study.SEEDS[a.shard :: 2]):
            for key in ARMS[:: 1 - 2 * (i ^ a.shard)]:
                train(a.root, key, seed, ids)
