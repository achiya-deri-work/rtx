"""Train with 8+2 only on per-head QKV in blocks 2–16 of the matched decoder."""

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import tail_head_muon as h
from . import tail_head_reference as reference

job = h.job
study = h.study
DEST = "head_hybrid"
MODES = ("raw", "matched")
ARMS = ("pre", "mx")


def source():
    return sha256(Path(__file__).read_bytes() + reference.source().encode()).hexdigest()


def control(root, arm, seed):
    if arm == "mx":
        return reference.load(root, seed)
    if arm != "pre":
        raise ValueError(arm)
    r = json.loads(h.path(root, arm, seed).read_text())
    h.check(r, study.read(root, arm, seed))
    return r


def finish(x, coefficients):
    for a, b, c in [coefficients] * 3 + [(2.0, -1.5, 0.5)] * 2:
        gram = torch.bmm(x, x.mT)
        delta = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, delta, x, beta=a)
    return x


def per_head_norm(x):
    return torch.linalg.vector_norm(x, dim=(1, 2), dtype=torch.float32)


def intervention(five, mode, coefficients):
    """The first 24 rows in the batch are the first block's three groups of eight heads."""
    if (
        mode not in MODES
        or five.ndim != 3
        or len(five) <= 24
        or len(five) % 24
        or five.shape[1:] != (64, 512)
    ):
        raise ValueError("Expected complete D512 QKV blocks")
    base = five[24:]
    x = finish(base, coefficients)
    start, raw = per_head_norm(base), per_head_norm(x)
    if mode == "matched":
        x = (x.float() * (start / raw.clamp_min(1e-20))[:, None, None]).to(x.dtype)
    actual = per_head_norm(x)
    # Report the AdamW-matched direction RMS before multiplication by LR.
    scale = 0.2 / 8
    cosine = (base.float() * x.float()).sum((1, 2)) / (start * actual).clamp_min(1e-20)
    err = (actual - start).abs() / start.clamp_min(1e-20)
    stats = torch.stack(
        [
            start.mean() * scale,
            raw.mean() * scale,
            actual.mean() * scale,
            cosine.mean(),
            err.mean(),
            err.max(),
        ]
    )
    return torch.cat((five[:24], x)), stats


class Policy:
    def __init__(self, mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.count = None

    def optimizer(self, model, masters):
        opt = h.heads(model, masters)
        mapping = {id(p): m for p, m in zip(model.parameters(), masters, strict=True)}
        targets = [
            mapping[id(layer.self_attn.qkv_proj.weight)] for layer in model.layers
        ]
        qkv = [m for m, views in opt.slices if len(views) == 24]
        if any(a is not b for a, b in zip(qkv, targets, strict=True)):
            raise ValueError("Unexpected layer order")
        self.n = 24 * len(targets)
        (g,) = opt.muon.param_groups
        if g["ns_steps"] != 5 or tuple(g["ns_coefficients"]) != (
            3.4445,
            -4.775,
            2.0315,
        ):
            raise ValueError("Expected baseline polynomial")
        # Otherwise the grouped adapter delegates update one to ordinary Torch Muon.
        for p in g["params"]:
            opt.muon.state[p]["momentum_buffer"] = torch.zeros_like(p)
        self.count = torch.zeros((), dtype=torch.int32, device=masters[0].device)
        self.total = torch.zeros(5, dtype=torch.float64, device=masters[0].device)
        self.peak = torch.zeros((), device=masters[0].device)
        return opt

    def orthogonalize(self, direction, group):
        five = reference.ordinary(direction, group)
        if direction.shape[1:] != (64, 512):
            return five
        if len(five) != self.n:
            raise ValueError("Unexpected QKV grouping")
        y, stats = intervention(five, self.mode, group["ns_coefficients"])
        self.count.add_(1)
        self.total.add_(stats[:5])
        torch.maximum(self.peak, stats[5], out=self.peak)
        return y

    def audit(self):
        n = int(self.count)
        return {
            "steps": n,
            "max_shift": float(self.peak),
            **dict(
                zip(
                    ("five_rms", "raw_rms", "applied_rms", "cosine", "mean_shift"),
                    (self.total / n).tolist(),
                    strict=True,
                )
            ),
        }


def path(root, arm, mode, seed):
    return root / DEST / f"{mode}-{arm}-{seed}.json"


def validate(r, ref, mode):
    study.match(r, ref)
    if (
        r["source"],
        r["hybrid_source"],
        r["name"],
        r["mode"],
        r["rng"],
        r["records"][0],
    ) != (job.source(), source(), ref["name"], mode, ref["rng"], ref["records"][0]):
        raise ValueError("Recipe or stream mismatch")
    if r["final"] in (r["init"], ref["final"]) or [
        z["step"] for z in r["records"]
    ] != list(range(0, 3001, 100)):
        raise ValueError("Inactive or incomplete intervention")
    z = r["audit"]
    if (
        z["steps"] != 3000
        or not 0 < z["cosine"] < 1
        or not 0 < z["five_rms"] < z["raw_rms"]
    ):
        raise ValueError("Invalid trajectory or update audit")
    if mode == "matched":
        if not (z["max_shift"] < 0.005 and z["mean_shift"] < 0.0005):
            raise ValueError("RMS mismatch")
    elif mode != "raw" or z["raw_rms"] != z["applied_rms"]:
        raise ValueError("Invalid unscaled update")


def train(root, arm, mode, seed, ids):
    ref = control(root, arm, seed)
    if ref["board"] != job.board():
        raise ValueError("Expected original board")
    dest = path(root, arm, mode, seed)
    if dest.exists():
        validate(json.loads(dest.read_text()), ref, mode)
        return
    policy = Policy(mode)
    print("START", mode, arm, seed, flush=True)
    start = time.monotonic()
    with (
        study.recipe(),
        patch.object(job, "optimizer", policy.optimizer),
        patch.object(job.grouped, "orthogonalize", policy.orthogonalize),
    ):
        r = job.train(study.CONFIG, arm, seed, ids)
    r.update(
        hybrid_source=source(),
        mode=mode,
        audit=policy.audit(),
        elapsed=time.monotonic() - start,
    )
    validate(r, ref, mode)
    data = json.dumps(r, allow_nan=False, indent=2)
    with dest.open("x") as f:
        f.write(data + "\n")
    print("CHECK", mode, arm, seed, r["audit"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=study.ROOT)
    parser.add_argument("--shard", type=int, choices=(0, 1), required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = parser.parse_args()
    study.tail_grid.setup()
    h.tail_margins.check(args.root)
    (args.root / DEST).mkdir(exist_ok=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        ids = job.eden_matrix.make_ids(study.CONFIG, job.TOKENS, False)
        for arm in args.arms:
            for i, seed in enumerate(study.SEEDS[args.shard :: 2]):
                for mode in MODES[:: 1 - 2 * (i ^ args.shard)]:
                    train(args.root, arm, mode, seed, ids)
