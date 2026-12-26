"""Separate nearest scales for SiTU dW and dX in fused NVFP4 training."""

from pathlib import Path
from unittest.mock import patch

import torch
from torch import Tensor
from torch._inductor import config

from rtx import experimental_dense_inductor as inline
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_e32 import Seeded
from rtx.kernels.situ_partner_tile import DenseJoint

from . import masked_situ_tokens as study
from . import report_situ_tokens as previous
from . import verify_situ_streams as streams

train = study.train
KEYS = ("mx", "16", "dw", "dx", "both", "first_dw", "last_dw")


def masks(mode, block):
    """True at a given side means using threshold 0.5 rather than a Philox draw."""
    if mode not in KEYS or block not in range(6):
        raise ValueError((mode, block))
    dx = mode in ("dx", "both")
    dw = (
        mode in ("dw", "both")
        or (mode == "first_dw" and block < 2)
        or (mode == "last_dw" and block >= 4)
    )
    return dx, dw


@torch.library.custom_op(
    "rtx_study::one_nearest_side", mutates_args=(), device_types="cuda"
)
def one_side(
    first: list[Tensor],
    second: list[Tensor],
    seeds: Tensor,
    index: int,
    start: int,
    other: int,
    gate: bool,
    tile: str,
    dw: bool,
) -> list[Tensor]:
    if tile != "64x32x128" or len(first) != 6 or len(second) != 6:
        raise ValueError("Expected the D512 pair")
    key = inline._key(seeds, index, first[0].device)

    def bind(values, offset, mode, nearest):
        if (
            values[0].device != key.device
            or values[0].data_ptr() % 8
            or not 512 <= offset < 2**31 - values[4].numel()
        ):
            raise ValueError("Invalid dense scale interval or operand")
        return inline.dense._join_spec(
            *values,
            key,
            mode,
            16,
            16,
            True,
            1,
            None,
            0,
            False,
            16,
            seed_rounder=streams.Nearest if nearest else lambda op: Seeded(op, offset),
        )

    a, m, k, params, out = bind(
        first, start, "partner_z_gu" if gate else "partner_z", not dw
    )
    b, n, h, params2, out2 = bind(second, other, "partner_z", dw)
    launch(DenseJoint(a, b, m, k, n, h, 32, 128), m, k, *params, *params2)
    return [*out, *out2]


@one_side.register_fake
def fake(first, second, seeds, index, start, other, gate, tile, dw):
    return inline._fake_pair(first, second, seeds, index, start, other, gate, tile)


class Rounding:
    def __init__(self, mode):
        self.mode = mode
        self.round = inline.DenseScaleRounding()
        self.sites = set()

    def __call__(self, graph):
        self.round(graph)
        pairs = [n for n in graph.nodes if n.target == inline._pair._opoverload]
        if not pairs:
            return
        # The trainer traverses blocks in reverse. Each contributes SiTU, O and QKV.
        assert {(p.args[3], p.args[6]) for p in pairs} == {
            (3 * i, g) for i in range(6) for g in (False, True)
        }
        assert len(pairs) == 12
        for p in pairs:
            block = 5 - p.args[3] // 3
            dx, dw = masks(self.mode, block)
            if dx or dw:
                if dx and dw:
                    inline._replace(p, streams.nearest, p.args)
                else:
                    inline._replace(p, one_side, (*p.args, dw))
                self.sites.add((block, p.args[6]))
        graph.lint()


def capture(a, mode, ids):
    rules = Rounding(mode)
    torch.compiler.reset()
    with config.patch(post_grad_custom_pre_pass=rules, fx_graph_cache=False):
        arm = train.DecoderArm(
            a, "mx" if mode == "mx" else "publish", ids, model_factory=train.build
        )
    assert arm.replay.graph is not None
    if mode != "mx":
        assert (
            rules.round.counts["situ"] == 6 and rules.round.counts["projections"] == 12
        )
    assert rules.sites == {
        (i, g) for i in range(6) if any(masks(mode, i)) for g in (False, True)
    }
    return arm, dict(rules.round.counts)


original = study.run


def run(opt, seed):
    r = original(opt, seed)
    prior = previous.load(previous.DEFAULT, opt, seed)
    assert r["final"]["rng"] == prior["final"]["rng"]
    for k in ("mx", "16"):
        assert r["history"][k] == prior["history"][k]
    r["masks"] = {k: [masks(k, i) for i in range(6)] for k in KEYS}
    r["source"].update(
        {
            p.name: previous.angle.digest(p)
            for p in map(Path, (__file__, streams.__file__))
        }
    )
    return r


if __name__ == "__main__":
    with (
        torch._dynamo.config.patch(recompile_limit=128),
        patch.multiple(study, KEYS=KEYS, capture=capture, run=run),
    ):
        study.main()
