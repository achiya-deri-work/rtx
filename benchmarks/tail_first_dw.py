"""Replace just the first QKV weight gradient in otherwise NVFP4 head-wise training."""

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from rtx.fp8_bwd import _intern_bwd_config, _mxfp8_linear_dw_op

from . import tail_head_hybrid as policy
from . import tail_head_muon as h
from .muon_mixed_forward import B

job, study = h.job, h.study
base = job.tail.base
MODES = ("bf16", "mx")
DEST = "first_dw"


def source():
    return sha256(
        Path(__file__).read_bytes()
        + policy.source().encode()
        + Path("rtx/experimental_direct_projection.py").read_bytes()
    ).hexdigest()


class FirstProduct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, mode):
        ctx.mode = mode
        return base.Probe.forward(ctx, x, w, False, False, False)

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        dy = dy.contiguous()
        # Reuse the original axis pack to preserve dX and both random draw offsets.
        draws = torch.rand(dy.numel() // 8 + 256, device=dy.device, dtype=torch.float32)
        qx, ax, _, _, fx, _, _, _, wt, wa = base._direct_axes(dy, draws[256:], [x, w])
        dx = base._gemm(qx, wt, ax, wa, fx, "plain")
        if ctx.mode == "bf16":
            dw = dy.T @ x
        elif ctx.mode == "mx":
            dw = _mxfp8_linear_dw_op(dy, x, w, _intern_bwd_config(B))
        else:
            raise ValueError(ctx.mode)
        return dx, dw, None


class FirstQKV(torch.nn.Module):
    def __init__(self, old, mode):
        super().__init__()
        if (
            mode not in MODES
            or old.precision != "nv"
            or old.weight.shape != (1536, 512)
        ):
            raise ValueError("Expected NVFP4 D512 fused QKV")
        self.weight = old.weight
        self.mode = mode
        self.common = False

    def forward(self, x):
        if self.common:
            return F.linear(x, self.weight)
        x = x.contiguous()
        return FirstProduct.apply(x.view(-1, 512), self.weight, self.mode).view(
            *x.shape[:-1], 1536
        )


def apply(model, mode):
    att = model.layers[0].self_attn
    att.qkv_proj = FirstQKV(att.qkv_proj, mode)
    return model


def path(root, mode, seed):
    return root / DEST / f"{mode}-{seed}.json"


def validate(r, ref, mode):
    study.match(r, ref)
    for k in ("source", "rng", "name"):
        if r[k] != ref[k]:
            raise ValueError("Changed " + k)
    if (
        r["first_dw"] != mode
        or r["worker"] != source()
        or r["records"][0] != ref["records"][0]
    ):
        raise ValueError("Incorrect starting state or policy")
    if r["final"] in (ref["final"], ref["init"]) or [
        v["step"] for v in r["records"]
    ] != list(range(0, 3001, 100)):
        raise ValueError("Inactive or incomplete intervention")


def train(root, mode, seed, ids):
    ref = policy.control(root, "pre", seed)
    if ref["board"] != job.board():
        raise ValueError("Wrong board")
    dest = path(root, mode, seed)
    if dest.exists():
        validate(json.loads(dest.read_text()), ref, mode)
        return
    print("START", mode, seed, flush=True)
    configure = study._configure

    def build(model, arm):
        if arm != "pre":
            raise ValueError(arm)
        return apply(configure(model, arm), mode)

    start = time.monotonic()
    with (
        study.recipe(),
        patch.object(study, "_configure", build),
        patch.object(job, "optimizer", h.heads),
    ):
        r = job.train(study.CONFIG, "pre", seed, ids)
    r.update(first_dw=mode, worker=source(), elapsed=time.monotonic() - start)
    validate(r, ref, mode)
    data = json.dumps(r, indent=2, allow_nan=False)
    with dest.open("x") as f:
        f.write(data + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument("--shard", type=int, choices=(0, 1), required=True)
    a = p.parse_args()
    study.tail_grid.setup()
    h.tail_margins.check(a.root)
    (a.root / DEST).mkdir(exist_ok=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        ids = job.eden_matrix.make_ids(study.CONFIG, job.TOKENS, False)
        for i, seed in enumerate(study.SEEDS[a.shard :: 2]):
            for key in MODES[:: 1 - 2 * (a.shard ^ i)]:
                train(a.root, key, seed, ids)
