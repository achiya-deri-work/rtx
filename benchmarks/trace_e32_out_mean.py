"""Replay two O gradient policies with and without QK/O dX two-choice packing."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from types import MethodType
from unittest.mock import patch

import numpy as np
import torch

from . import report_masked_e32_gradients as archive
from . import trace_masked_e32_gradients as probe
from . import train_e32_out_mean as train

study = probe.study
pack = train.prior.pack
direct = train.direct
KEYS = ("nv", "qko_dx", "mean", "pair_mean")


class Switch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, plan, flag):
        ctx.save_for_backward(x, w, flag)
        ctx.plan = plan
        return direct._direct_forward(x, w, plan[0])

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        x, w, flag = ctx.saved_tensors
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
        corrected = train.mean.correct(dx, y, w, qx, ax, fx, "target")
        return torch.where(flag, corrected, dx), dw, None, None


def out(self, x):
    x, alt = study.Fork.apply(x.contiguous(), self.switch[self.x_index])
    w, other = study.Fork.apply(self.weight, self.switch[self.w_index])
    nv = Switch.apply(x.view(-1, 512), w, self.plan, self.correction).view_as(x)
    mx = study.mxfp8_linear(
        alt, other, autotune=False, dynamic_config=self.f, backward_config=self.b
    )
    return study._Value.apply(nv, mx)


def make(a, ids, ref, doc, policy):
    factory = study.build
    original = direct._axes_impl
    counts = Counter()

    def build(cfg, name):
        model = factory(cfg, name)
        model.correction = torch.zeros((), device="cuda", dtype=torch.bool)
        for layer in model.layers:
            mod = layer.self_attn.out_proj
            mod.correction = model.correction
            mod.forward = MethodType(out, mod)
        return model

    def axes(y, u, sources, *, seeded=False):
        assert not seeded and y.shape[0] == 8192

        def bind(partials, rotated):
            assert partials and not rotated
            counts[y.size(1)] += 1
            return pack.producer(policy, y.size(1))

        with patch.object(pack.dual, "DualGradient", bind):
            return original(y, u, sources, seeded=seeded)

    with patch.object(study, "build", build), patch.object(direct, "_axes_impl", axes):
        arm = study.make(a, ids, dict(ref, history={"publish": doc["history"][policy]}))
    assert counts == {512: 54, 1536: 54}
    return arm


def replay(arms, a, ids, ref, meta, doc):
    raw, fields, info = archive.read(archive.ROOT, a.opt, a.seed)
    assert info["meta"] == meta == doc["meta"]
    for arm in arms:
        study.reset(arm, a, ids, ref)
        arm.model.correction.fill_(False)
    native, paired = arms
    data, logs = [], []
    for i, step in enumerate(archive.STEPS):
        while native.cursor < step - 1:
            native.advance(min(93, step - 1 - native.cursor))
        assert native.history == doc["history"]["nv"][: step - 1]
        rng = native.rng.clone()
        saved = [x.detach().clone() for x in study.state(native)]
        rows = {}
        logs.append({})
        for key in ("all", "pair_mean", "qko_dx", "mean", "nv"):
            arm = paired if key in ("qko_dx", "pair_mean") else native
            study.restore(arm, saved, step - 1, rng)
            study.select(arm, "all" if key == "all" else "nv")
            arm.model.correction.fill_(key in ("mean", "pair_mean"))
            arm.advance(1)
            row = arm.history[-1]
            current = probe.measure(arm, saved)
            logs[-1][key] = row
            if key == "all":
                assert row == info["logs"][i]["all"]
                target = current
                routes = probe.verify_routes(arm)
                next_rng = arm.rng.clone()
                continue
            study.job.equal(routes, study.routes(arm))
            assert torch.equal(next_rng, arm.rng)
            assert row[:2] == info["logs"][i]["nv"][:2]
            if i == 0:
                assert row == doc["history"][key][0], (key, row, doc["history"][key][0])
            rows[key] = torch.stack(
                [probe.stats(target[f], current[f]) for f in fields]
            )
        result = torch.stack([rows[k] for k in KEYS]).cpu().numpy()
        np.testing.assert_array_equal(result[0], raw[i, 0].astype(result.dtype))
        assert logs[-1]["nv"] == info["logs"][i]["nv"]
        data.append(result)
        del target, current, saved
        if step in (1, 64, 384, 1500):
            print("matched", a.opt, a.seed, step, flush=True)
    assert native.history == doc["history"]["nv"]
    return np.stack(data), {
        "meta": meta,
        "fields": fields,
        "keys": KEYS,
        "steps": archive.STEPS,
        "logs": logs,
        "source": {
            **train.sources(),
            **{
                p.name: sha256(p.read_bytes()).hexdigest()
                for p in map(Path, (__file__, probe.__file__, study.__file__))
            },
        },
    }


def run(board, root):
    arms = None
    for seed in archive.SEEDS:
        a, ids, ref, meta = study.archive.inputs(board, seed)
        tag = f"{a.opt}{seed}"
        doc = json.loads((root / f"{tag}.json").read_bytes())
        if arms is None:
            arms = [make(a, ids, ref, doc, k) for k in KEYS[:2]]
        data, record = replay(arms, a, ids, ref, meta, doc)
        with (root / f"{tag}.npz").open("xb") as f:
            np.savez_compressed(
                f, data=data, metadata=json.dumps(record, allow_nan=False)
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("root", type=Path)
    args = p.parse_args()
    study.setup()
    torch.set_float32_matmul_precision("highest")
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(args.board, args.root)
