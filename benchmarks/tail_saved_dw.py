"""Does increasing dDown precision help with the preactivations we already save?"""

import argparse
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import tail_situ_parts as parts
from . import tail_step_loss as probe

edges = probe.edges
original = edges.policy
identity = probe.source
DEST = probe.DEST / "saved"
CASES = ("nv", "situ_dw", "bf16_dw", "mx_dw")
tail = edges.job.tail


def source():
    return sha256(Path(__file__).read_bytes() + identity().encode()).hexdigest()


def saved_product(pre, dy, w, mode):
    g, u = tail.unpack_pre(pre)
    z = tail.decoder.situ_glu(g, u)
    if mode == "bf16":
        return dy.T @ z
    if mode != "mx":
        raise ValueError(mode)
    f = probe.s.first
    return f._mxfp8_linear_dw_op(dy, z, w, f._intern_bwd_config(f.B))


class Saved(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gu, down, plan, mode):
        ctx.part = mode
        ctx.down_weight = down.detach()
        return tail.eden._SiTU.forward(ctx, x, gu, down, 0.5, plan, False, None)

    @staticmethod
    def backward(ctx, dy):
        pre = ctx.saved_tensors[1]
        dx, dg, *_ = tail.eden._SiTU.backward(ctx, dy)
        dd = saved_product(pre, dy.contiguous(), ctx.down_weight, ctx.part)
        return dx, dg, dd, None, None


@contextmanager
def policy(model, case):
    if case in ("nv", "situ_dw"):
        with original(model, case):
            yield
        return
    if case not in CASES:
        raise ValueError(case)

    def layer(mod, mode, x):
        return Saved.apply(
            x.view(-1, 512),
            mod.source.gate_up_proj.weight,
            mod.source.down_proj.weight,
            mod.plan,
            case.split("_")[0],
        ).view_as(x)

    with patch.object(edges, "situ", layer), original(model, "situ_dw"):
        yield


def report():
    from . import report_tail_step_loss as audit

    with patch.object(parts, "source", source), patch.object(parts, "CASES", CASES):
        rows = list(parts.validate(DEST))
    per, summary = audit.summarize([{**r, "control": "nv"} for r in rows])
    audit.write(DEST / "seeds.csv", per)
    audit.write(DEST / "summary.csv", summary)
    for r in summary:
        print(
            r["step"],
            r["case"],
            *[round(r[k] * 1e6, 1) for k in ("actual", "lo", "hi")],
            r["lower"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("states", type=Path, nargs="?")
    p.add_argument("--shard", type=int, choices=(0, 1))
    a = p.parse_args()
    if a.states is None and a.shard is None:
        report()
    elif a.shard is None or a.states is None:
        p.error("Provide both states and shard")
    else:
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
