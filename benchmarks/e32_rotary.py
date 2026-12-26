"""Study folding inverse D64 RoPE and QK normalization into E32 QKV gradient packing."""

import argparse
import json
from pathlib import Path
from types import MethodType
from unittest.mock import patch

import torch
from torch import Tensor

from rtx import experimental_dense_inductor as rounding
from rtx import experimental_direct_projection as direct
from rtx.experimental_dx_inductor import ProjectionScaleRounding
from rtx.fp4 import _check_sm12x
from rtx.kernels.eden_direct import RoundAxes, RoundBoth
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_e32 import Seeded
from rtx.kernels.situ_eden import prepare

from . import compare_masked_e32_updates as stack
from . import situ_h128_rotary as rotary
from .situ_h128_front import _packed_attention
from .situ_projection_rng import fake, match

PRIOR = Path("docs/nvfp4_goal/masked_e32/stack/repair")
BASE = "nv_repair"


@torch.library.custom_op(
    "rtx_study::e32_rotary_seed", mutates_args=(), device_types="cuda"
)
def packed(
    inputs: list[Tensor], seeds: Tensor, index: int, tiles: int, fit_qk: bool = False
) -> list[Tensor]:
    y, norm, c, s, q, k, v, x, w = inputs
    _check_sm12x(y.device)
    if tiles not in (1, 2, 4) or y.shape != (16, 512, 1536):
        raise ValueError("Expected E32 training at 8192 tokens")
    key = rounding._key(seeds, index, y.device)
    direct._check_buffers(
        y.device, [x, w], [((8192, 512), torch.bfloat16), ((1536, 512), torch.bfloat16)]
    )
    if x.data_ptr() % 32 or w.data_ptr() % 32:
        raise ValueError("Expected aligned projection sources")
    qx, tx, qw, tw, peaks, part = rotary.rotary.transform(
        y, norm, c, s, q, k, v, rows=8, tiles=tiles, zero_safe=tiles > 1, fit_qk=fit_qk
    )
    _, ax, _, aw, fx, fw, *extra = direct._axes_fake(y.flatten(0, 1), c, [x, w])
    left, right = (prepare("partner_z", *t.shape, pack_scales=True) for t in (tx, tw))
    op = RoundBoth(Seeded(left, 256), Seeded(right, 256 + tx.numel()))
    launch(
        RoundAxes(op),
        *x.shape,
        x,
        w,
        *extra,
        tx,
        tw,
        *peaks.split(1),
        key,
        key,
        ax,
        aw,
        fx,
        fw,
    )
    return [qx, ax, qw, aw, fx, fw, *extra, part]


@packed.register_fake
def fake_packed(inputs, seeds, index, tiles, fit_qk=False):
    return fake(inputs, seeds, index, tiles)


class RotaryRounding(ProjectionScaleRounding):
    """Compile-only path. The wider eager operator cannot run at D512."""

    def __init__(self, *, fit_qk=False):
        super().__init__()
        self.fit_qk = fit_qk

    def uuid(self):
        return rounding.get_hash_for_files(
            (__file__, rotary.rotary.__file__), extra=str((super().uuid(), self.fit_qk))
        )

    def __call__(self, graph):
        for node in list(graph.nodes):
            if node.target != rotary.axes._opoverload:
                continue
            draws = node.args[7]
            site = match(draws)
            if not site or site[2] != 8192 * 1536 // 8 + 256 or node.kwargs:
                raise RuntimeError("Unrecognized E32 projection seed")
            seeds, index, length = site
            inputs = [*node.args[:7], *node.args[8:10]]
            tiles = node.args[10] if len(node.args) == 11 else 1
            rounding._replace(node, packed, (inputs, seeds, index, tiles, self.fit_qk))
            rand = draws.args[0]
            for old in (draws, rand, rand.args[1]):
                graph.erase_node(old)
            self.counts["rotary"] += 1
            self.counts["projections"] += 1
            self.counts["bytes"] += length * 4
        super().__call__(graph)


def compare(board, tiles, trace=False):
    control = json.loads((PRIOR / f"e32repair{board}.json").read_bytes())
    interleave = stack.run.interleave
    job = stack.archive.job
    build = job.build
    counts = {}

    def measure(keys, reverse, create, validate):
        names = (BASE, *(f"tile{t}" for t in tiles))
        if not trace:
            names = ("mx_repair", *names)

        def make(name):
            if not name.startswith("tile"):
                return create(name)

            def candidate(a, key):
                model = build(a, key)
                for layer in model.layers:
                    attn = layer.self_attn
                    attn.qk_tiles = int(name[-1])
                    attn.forward = MethodType(_packed_attention, attn)
                return model

            compiler = RotaryRounding()
            with (
                patch.object(job, "build", candidate),
                patch.object(rounding, "DenseScaleRounding", return_value=compiler),
            ):
                result = create(BASE)
            counts[name] = dict(compiler.counts)
            assert counts[name] == dict(control["dense_counts"], rotary=6)
            return result

        def check(arms):
            scores = {}
            for name, arm in arms.items():
                ref = BASE if name.startswith("tile") else name
                assert arm.history == control["history"][ref][: arm.cursor], (
                    name,
                    arm.cursor,
                )
                scores[name] = arm.check(arm.ids[1500:])
            for name in counts:
                assert scores[name] == scores[BASE]
                assert torch.equal(arms[name].rng, arms[BASE].rng)
                job.equal(arms[name].opt.state(), arms[BASE].opt.state())
            assert torch.isfinite(torch.tensor(list(scores.values()))).all()
            return scores

        if not trace:
            return interleave(names, reverse, make, check)
        assert len(names) == 2
        arms = {k: make(k) for k in (names[::-1] if reverse else names)}
        check(arms)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for k, arm in arms.items():
            with torch.cuda.nvtx.range("updated_" + k):
                arm.advance(12)
                torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        print("verified 24", check(arms))
        return {}

    with patch.object(stack.run, "interleave", measure):
        result = stack.compare(board, bool(board), repair=True)
    assert result["ref"] == control["ref"]
    result["rotary_counts"] = counts
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("out", type=Path)
    p.add_argument("--tiles", type=int, nargs="+", choices=(1, 2, 4), default=[1, 2, 4])
    p.add_argument("--trace", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    stack.archive.job.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        data = compare(args.board, args.tiles, args.trace)
        if not args.trace:
            stack.run.large.control.write(args.out, data)
