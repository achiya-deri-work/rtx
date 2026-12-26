"""Separate gate/up from down dW on the exact original single-step grid."""

import argparse
import json
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from rtx.experimental_mxfp8_glu import saved_situ

from . import tail_step_loss as probe

edges = probe.edges
original = edges.policy
identity = probe.source
DEST = probe.DEST / "parts"
CASES = ("nv", "situ_dw", "gu_dw", "down_dw", "mx_dw")


def source():
    return sha256(
        Path(__file__).read_bytes()
        + identity().encode()
        + Path("rtx/experimental_mxfp8_glu.py").read_bytes()
    ).hexdigest()


class Part(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gu, down, plan, mode):
        ctx.part = mode
        ctx.inputs = x.detach(), gu.detach(), down.detach()
        return edges.job.tail.eden._SiTU.forward(
            ctx, x, gu, down, 0.5, plan, False, None
        )

    @staticmethod
    def backward(ctx, dy):
        dx, dg, dd, *_ = edges.job.tail.eden._SiTU.backward(ctx, dy)
        fn = saved_situ if ctx.part == "mx" else edges.high
        with torch.enable_grad():
            args = [v.requires_grad_() for v in ctx.inputs]
            _, g, d = torch.autograd.grad(fn(*args), args, dy)
        return (
            dx,
            dg if ctx.part == "down" else g,
            dd if ctx.part == "gu" else d,
            None,
            None,
        )


@contextmanager
def policy(model, case):
    if case in ("nv", "situ_dw"):
        with original(model, case):
            yield
        return
    if case not in CASES:
        raise ValueError(case)

    def layer(mod, mode, x):
        return Part.apply(
            x.view(-1, 512),
            mod.source.gate_up_proj.weight,
            mod.source.down_proj.weight,
            mod.plan,
            case.split("_")[0],
        ).view_as(x)

    with patch.object(edges, "situ", layer), original(model, "situ_dw"):
        yield


def validate(root=DEST):
    for seed in probe.study.SEEDS:
        for n in probe.s.STEPS:
            name = f"{seed}-{n}.json"
            ref = json.loads((probe.DEST / name).read_text())
            data = json.loads((root / name).read_text())
            if data["meta"] != {**ref["meta"], "source": source()}:
                raise ValueError("Different probe state")
            controls = [r for r in ref["rows"] if r["case"] in ("nv", "situ_dw")]
            if [r for r in data["rows"] if r["case"] in ("nv", "situ_dw")] != controls:
                raise ValueError("Failed exact replay")
            if [(r["batch"], r["draw"], r["case"]) for r in data["rows"]] != [
                (b, d, c)
                for b in range(probe.BATCHES)
                for d in range(probe.DRAWS)
                for c in CASES
            ]:
                raise ValueError("Incomplete split")
            yield from ({"step": n, "seed": seed, **r} for r in data["rows"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("states", type=Path)
    p.add_argument("--shard", type=int, choices=(0, 1), required=True)
    a = p.parse_args()
    probe.study.tail_grid.setup()
    DEST.mkdir(exist_ok=True)
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        patch.object(edges, "policy", policy),
        patch.object(edges, "CASES", CASES),
        patch.object(probe, "source", source),
    ):
        ids = probe.job.eden_matrix.make_ids(
            probe.study.CONFIG, probe.job.TOKENS, False
        )
        new = probe.fresh()
        for seed in probe.study.SEEDS[a.shard :: 2]:
            probe.run(a.states, DEST, seed, ids, new)
