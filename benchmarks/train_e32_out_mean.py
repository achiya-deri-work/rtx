"""Does a sequence mean correction complement two-choice QK and O packing on E32?"""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from types import MethodType
from unittest.mock import patch

import torch

from . import report_e32_selective_dy as records
from . import trace_out_mean as mean
from . import train_e32_selective_dy as prior

base = prior.base
direct = prior.pack.direct
CONTROLS = ("mx", "nv", "qko_dx")
KEYS = (*CONTROLS, "mean", "pair_mean")


class CorrectO(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, plan):
        ctx.save_for_backward(x, w)
        ctx.plan = plan
        return direct._direct_forward(x, w, plan[0])

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        y = grad.contiguous()
        _, dx_tile, dw_tile, order = ctx.plan
        draws = torch.rand(y.numel() // 8 + 256, device=y.device, dtype=torch.float32)
        qx, ax, qw, aw, fx, fw, xt, xa, wt, wa = direct._direct_axes(
            y, draws[256:], [x, w]
        )
        dx, dw = direct._direct_products(
            [qx, wt, ax, wa, fx],
            [qw, xt, aw, xa, fw],
            dx_tile,
            dw_tile,
            order == "dx_first",
        )
        return mean.correct(dx, y, w, qx, ax, fx, "target"), dw, None


def forward(layer, x):
    if x.shape != (16, 512, 512) or layer.plan[3] not in ("dx_first", "dw_first"):
        raise ValueError("Expected E32 O with both gradient products")
    return CorrectO.apply(
        x.contiguous().view(-1, 512), layer.weight, layer.plan
    ).view_as(x)


def capture(a, ids, ref, key):
    if key in CONTROLS:
        return prior.capture(a, ids, ref, key)
    job = base.archive.job
    original = job.build

    def build(cfg, name):
        model = original(cfg, name)
        assert name == "publish" and len(model.layers) == 6
        for layer in model.layers:
            att = layer.self_attn
            assert not att.causal and att.qk_norm.eps == 1e-6
            assert layer.mlp.sinkhorn_length == 512
            assert isinstance(att.out_proj, job.Direct)
            att.out_proj.forward = MethodType(forward, att.out_proj)
        return model

    with patch.object(job, "build", build):
        return prior.capture(a, ids, ref, {"mean": "nv", "pair_mean": "qko_dx"}[key])


def sources():
    return {
        **prior.sources(),
        **{
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(Path, (__file__, mean.__file__))
        },
    }


def run(board, seed, owners, counts):
    a, ids, ref, meta, plan = prior.setup(board, seed)
    raw = (records.ROOT / f"{a.opt}{seed}.json").read_bytes()
    control = json.loads(raw)
    extra, window = base.prior.additional_holdout(a)
    assert (
        meta == control["meta"]
        and window == control["extra"]
        and plan == control["plan"]
    )
    assert ref["reverse"] == control["reverse"] and a.steps == 1500
    final = {}

    def make(k):
        if k in owners:
            return base.reuse(owners[k], a, ids, ref)
        owners[k], counts[k] = capture(a, ids, ref, k)
        return owners[k]

    def check(arms):
        scores = {}
        step = arms["nv"].cursor
        prev = next(c["scores"] for c in control["checks"] if c["step"] == step)
        for k, arm in arms.items():
            assert arm.init == ref["init"] and arm.replay.graph is not None
            if k != "mx":
                assert counts[k] == control["counts"]["nv"]
                assert torch.equal(arm.rng, arms["nv"].rng)
                assert arm.history[0][:2] == arms["nv"].history[0][:2]
            scores[k] = arm.check(ids[a.steps :])
            if k in CONTROLS:
                assert (
                    arm.history == control["history"][k][:step] and scores[k] == prev[k]
                ), (k, step)
            if step == 1500:
                assert torch.stack([t.isfinite().all() for t in arm.opt.state()]).all()
                native = arm.check(extra)
                common = (
                    native if k == "mx" else base.prior.common(arms["mx"], arm, extra)
                )
                assert arm.check(extra) == native
                final[k] = {
                    "native": native,
                    "common": common,
                    "rng": sha256(arm.rng.numpy()).hexdigest(),
                }
                if k in CONTROLS:
                    assert final[k] == control["final"][k]
        assert len({arms[k].history[0][2] for k in KEYS[1:]}) == 4
        return scores

    with patch.object(base.timing, "REPEATS", 93):
        data = base.timing.interleave(KEYS, ref["reverse"], make, check)
    return dict(
        data,
        meta=meta,
        extra=window,
        final=final,
        plan=plan,
        source=sources(),
        controls=sha256(raw).hexdigest(),
        counts=counts,
        reverse=ref["reverse"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    base.study.setup()
    torch.set_float32_matmul_precision("highest")
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        owners, counts = {}, {}
        for seed in base.archive.SEEDS:
            target = args.out / f"{base.archive.OPTS[args.board]}{seed}.json"
            if target.exists():
                raise FileExistsError(target)
            result = run(args.board, seed, owners, counts)
            with target.open("x") as f:
                json.dump(result, f, allow_nan=False)
            print(
                "saved",
                target,
                {k: v["native"][0] for k, v in result["final"].items()},
                flush=True,
            )
