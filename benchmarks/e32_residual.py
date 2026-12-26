"""Fold the shared branch and residual into full-width E32 token reduction."""

import argparse
import json
import operator
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from torch import Tensor

from rtx.experimental_situ_inductor import E32SiTUBackward
from rtx.experimental_situ_moe import _check_buffers, _layout, _reduce

from . import e32_route_overlap as ov

MX = "mx_side_count"
NV = "nv_side_direct_count"
TILES = {
    "v4": (4, 32, 128),
    "v8": (8, 32, 128),
    "small": (8, 16, 128),
    "wide": (8, 32, 256),
}
NORMS = {f"norm{w}": w for w in (1, 2, 4, 8)}


@torch.library.custom_op(
    "rtx_study::e32_residual", mutates_args=(), device_types="cuda"
)
def residual(
    x: Tensor,
    ids: Tensor,
    w: Tensor,
    inverse: Tensor,
    shared: Tensor,
    skip: Tensor,
    tile: str,
) -> Tensor:
    from rtx.kernels.mxfp8_moe_token_reduce import compile_panel_reduce

    n, d, e, c, k, cs = _layout(ids, inverse, x.shape[1])
    if (n, d, e, c, k, cs) != (8192, 512, 32, 1024, 4, 1024):
        raise ValueError("Expected 8K E32 top-four D512")
    _check_buffers(
        ids.device,
        [x, w, shared, skip],
        [
            ((e * cs, d), torch.bfloat16),
            ((e, c), torch.float32),
            ((n, d), torch.bfloat16),
            ((16, 512, d), torch.bfloat16),
        ],
    )
    vector, lanes, threads = TILES[tile]
    if (x.data_ptr() | shared.data_ptr() | skip.data_ptr()) % (vector * 2):
        raise ValueError("Unaligned E32 residual source")
    with torch.cuda.device(x.device):
        out = torch.empty_like(skip)
        fn = compile_panel_reduce(
            n,
            d,
            e,
            c,
            k,
            cs,
            d,
            True,
            vector=vector,
            lanes=lanes,
            threads=threads,
            add_shared=True,
            add_residual=True,
        )
        fn(x, ids, inverse, w, shared, out.view(n, d), skip.view(n, d))
    return out


@residual.register_fake
def _fake(x, ids, w, inverse, shared, skip, tile):
    return torch.empty_like(skip)


@torch.library.custom_op("rtx_study::e32_norm", mutates_args=(), device_types="cuda")
def norm(
    x: Tensor,
    ids: Tensor,
    w: Tensor,
    inverse: Tensor,
    shared: Tensor,
    skip: Tensor,
    gain: Tensor,
    tile: str,
) -> tuple[Tensor, Tensor, Tensor]:
    from rtx.kernels.rms_residual import compile_shared_combine_norm

    if _layout(ids, inverse, x.shape[1]) != (8192, 512, 32, 1024, 4, 1024):
        raise ValueError("Expected 8K E32 top-four D512")
    _check_buffers(
        ids.device,
        [x, w, shared, skip, gain],
        [
            ((32768, 512), torch.bfloat16),
            ((32, 1024), torch.float32),
            ((8192, 512), torch.bfloat16),
            ((16, 512, 512), torch.bfloat16),
            ((512,), torch.bfloat16),
        ],
    )
    if any(t.data_ptr() % 16 for t in (x, shared, skip, gain)):
        raise ValueError("Unaligned E32 normalization source")
    outputs = _fake_norm(x, ids, w, inverse, shared, skip, gain, tile)
    with torch.cuda.device(x.device):
        fn = compile_shared_combine_norm(NORMS[tile], x.device.index)
        args = tuple(a.view(-1) for a in (inverse, w, shared, skip, gain, *outputs))
        fn(x.view(-1), args, 8192, 512)
    return outputs


@norm.register_fake
def _fake_norm(x, ids, w, inverse, shared, skip, gain, tile):
    return torch.empty_like(skip), torch.empty_like(skip), w.new_empty((16, 512, 1))


def fold_norm(graph, plus, args):
    def one(n, target):
        (user,) = [u for u in n.users if u.target == target]
        assert not user.kwargs
        return user

    cast = torch.ops.prims.convert_element_type.default
    fp = one(plus, cast)
    square = one(fp, torch.ops.aten.pow.Tensor_Scalar)
    avg = one(square, torch.ops.aten.mean.dim)
    plus_eps = one(avg, torch.ops.aten.add.Tensor)
    inv = one(plus_eps, torch.ops.aten.rsqrt.default)
    scale = one(inv, torch.ops.aten.mul.Tensor)
    affine = one(scale, torch.ops.aten.mul.Tensor)
    y = one(affine, cast)
    gain = affine.args[1]
    assert fp.args[1] == torch.float32 and square.args[1] == 2
    assert list(avg.args[1]) == [-1] and avg.args[2] and plus_eps.args[1] == 1e-6
    assert scale.args == (fp, inv) and affine.args[0] is scale
    assert gain.target == cast and gain.args[1] == torch.float32
    assert y.args[1] == torch.bfloat16
    with graph.inserting_before(plus):
        fused = graph.call_function(
            norm._opoverload, args=(*args[:-1], gain.args[0], args[-1])
        )
        fused.meta["val"] = tuple(v.meta["val"] for v in (plus, y, inv))
        for index, old in enumerate((plus, y, inv)):
            new = graph.call_function(operator.getitem, args=(fused, index))
            new.meta["val"] = old.meta["val"]
            old.replace_all_uses_with(new)
    for n in (y, affine, scale, inv, plus_eps, avg, square, fp, plus):
        graph.erase_node(n)
    if not gain.users:
        graph.erase_node(gain)


class Fold(E32SiTUBackward):
    def __init__(self, tile):
        super().__init__(reuse_dy=True)
        self.tile = tile
        self.sites = 0

    def __call__(self, graph):
        super().__call__(graph)
        if not self.tile:
            return

        def only(n, target):
            (user,) = n.users
            assert user.target == target and not user.kwargs
            return user

        cast = torch.ops.prims.convert_element_type.default
        add = torch.ops.aten.add.Tensor
        for reduce in list(graph.nodes):
            if reduce.target != _reduce._opoverload or reduce.args[-1] is not True:
                continue
            join = only(reduce, add)
            assert join.args[0] is reduce
            wide = join.args[1]
            shared, dtype = wide.args
            assert (
                wide.target == cast and dtype == torch.float32 and len(wide.users) == 1
            )
            low = only(join, cast)
            assert low.args[1] == torch.bfloat16
            view = only(low, torch.ops.aten.reshape.default)
            plus = only(view, add)
            skip, rhs = plus.args
            assert rhs is view and skip.meta["val"].shape == (16, 512, 512)
            # Torch 2.15 keeps the two adds in FP32, rounding before RMSNorm.
            args = (*reduce.args[:4], shared, skip, self.tile)
            if self.tile in NORMS:
                fold_norm(graph, plus, args)
            else:
                plus.target = residual._opoverload
                plus.args = args
                plus.meta["eager_input_vals"] = (
                    torch.fx.map_arg(plus.args, lambda n: n.meta["val"]),
                    {},
                )
            for node in (view, low, join, wide, reduce):
                graph.erase_node(node)
            self.sites += 1
        graph.lint()


def run(board, reverse, tiles, matched=False, *, axes=()):
    from . import situ_mx_output

    formats = ("mx", "nv") if matched else ("nv",)
    labels = [MX, NV, *(f"{p}_side_{t}_count" for t in tiles for p in formats)]
    labels.extend(f"nv_side_{key}_count" for key in axes)
    counts = {}
    calls = iter(reversed(labels) if bool(board) ^ reverse else labels)
    job = ov.study.job
    original = job.capture
    sites = {}

    def capture(*args):
        key = next(calls)
        if key == MX:
            return original(*args)
        tile = "" if key == NV else key.split("_")[2]
        mode = tile if tile in axes else ""
        schedule = Fold("v4" if mode else tile)
        mx = key.startswith("mx")
        if mx:
            with (
                patch.object(ov.mx, "saved_situ_experts", situ_mx_output.saved),
                patch.object(
                    job.base, "capture", partial(job.base.capture, mx_pass=schedule)
                ),
            ):
                arm = original(*args)
        else:
            from .e32_axes import projection_capture

            with (
                patch.object(job.study, "E32SiTUBackward", return_value=schedule),
                projection_capture(mode) if mode else nullcontext() as stats,
            ):
                arm = original(*args)
            if mode:
                counts[key] = dict(stats)
        sites[key] = [schedule.reused, schedule.sites]
        assert sites[key] == [0 if mx else 6, 6 if tile else 0], sites
        return arm

    with patch.object(job, "capture", capture):
        result = ov.run(board, reverse, labels, [512, 2])
    if axes:
        result["projection_counts"] = counts
    return dict(result, sites=sites)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("out", type=Path)
    p.add_argument("tiles", nargs="+", choices=(*TILES, *NORMS))
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--matched", action="store_true")
    p.add_argument(
        "--axes", nargs="+", choices=("zero", "rotary", "rotary+zero"), default=[]
    )
    a = p.parse_args()
    if a.axes and (
        not a.matched or a.tiles != ["v4"] or len(a.axes) != len(set(a.axes))
    ):
        p.error("Use v4 --matched and unique projection candidates")
    if a.out.exists() or len(set(a.tiles)) != len(a.tiles):
        p.error("Choose a new output and distinct tiles")
    ov.study.job.base.study.setup()
    torch.set_float32_matmul_precision("highest")
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        data = run(a.board, a.reverse, a.tiles, a.matched, axes=a.axes)
    with a.out.open("x") as f:
        json.dump(data, f, allow_nan=False)
