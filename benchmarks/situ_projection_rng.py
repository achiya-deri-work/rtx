"""Reuse Inductor's original packed Philox seeds in two H128 model adjoints.

For logical scale i the dX operand reads counter 256+i and dW reads
256+M*N/16+i. The swizzled destination never enters the RNG index.
Inductor creates the original seed vector before the consumer. It stays
live through both reads on the caller stream. No scratch or generator is
shared across invocations. The 256 unused sign draws remain reserved.
"""

import torch
from torch import Tensor
from torch._inductor import inductor_prims as prims
from torch.fx import Node

from rtx import experimental_direct_projection as direct
from rtx.fp4 import _check_sm12x
from rtx.kernels.eden_direct import RoundAxes, RoundBoth
from rtx.kernels.eden_dual_gradient import DualGradient
from rtx.kernels.mxfp8_saved import launch

from . import situ_h128_rotary as rotary
from .situ_axis_rng import Inline
from .situ_share_dy import ShareGradient


@torch.library.custom_op(
    "rtx_study::projection_seed", mutates_args=(), device_types="cuda"
)
def projection_seed(
    inputs: list[Tensor], seeds: Tensor, index: int, tiles: int
) -> list[Tensor]:
    y, *args = inputs
    _check_sm12x(y.device)
    if (
        seeds.device != y.device
        or seeds.dtype != torch.int64
        or seeds.ndim != 1
        or not seeds.is_contiguous()
        or not 0 <= index < seeds.numel()
    ):
        raise ValueError("Expected one Inductor seed from a contiguous CUDA vector")
    key = seeds.narrow(0, index, 1).view(torch.int32)
    if not (tiles in (0, 1, 2, 4) and len(inputs) == (9 if tiles else 3)):
        raise ValueError("Unexpected projection adjoint arguments")
    x, w = args[-2:]
    m, d = x.shape
    n = 3 * d if tiles else d
    if (
        d not in ((768, 1024) if tiles else (512, 768, 1024))
        or m % 512
        or not 0 < m <= 65536
    ):
        raise ValueError("Expected aligned projection tokens")
    direct._check_buffers(
        y.device,
        [y, x, w],
        [
            ((m // 512, 512, n) if tiles else (m, n), torch.bfloat16),
            ((m, d), torch.bfloat16),
            ((n, d), torch.bfloat16),
        ],
    )
    if tiles:
        if x.data_ptr() % 32 or w.data_ptr() % 32:
            raise ValueError("Expected 32-byte aligned QKV sources")
        qx, tx, qw, tw, peaks, part = rotary.rotary.transform(
            y, *args[:-2], rows=8, tiles=tiles, zero_safe=tiles > 1
        )
    else:
        dummy = y.new_empty(128, dtype=torch.float32)
        qx, tx, qw, tw, peaks = direct._dual_peaks_fake(y, dummy, dummy)
        launch(
            DualGradient(True, False),
            m,
            n,
            y if y.data_ptr() % 16 == 0 else y.clone(),
            dummy,
            dummy,
            qx,
            tx,
            qw,
            tw,
            peaks.new_empty(2 * (m * n // 4096)),
            peaks,
        )
        x, w = (t if t.data_ptr() % 32 == 0 else t.clone() for t in (x, w))
    ax, aw = (t.new_empty(t.shape, dtype=torch.float8_e4m3fn) for t in (tx, tw))
    fx, fw = peaks.new_empty(2), peaks.new_empty(2)
    extra = [*direct._alloc(x, d, m), *direct._alloc(w, d, n)]
    assert tx.numel() == tw.numel() == m * n // 16
    rounding = RoundBoth(Inline(tx, 256), Inline(tw, 256 + tx.numel()))
    launch(
        RoundAxes(rounding),
        m,
        d,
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
    out = [qx, ax, qw, aw, fx, fw, *extra]
    if tiles:
        out.append(part)
    return out


@projection_seed.register_fake
def fake(inputs, seeds, index, tiles):
    y = inputs[0]
    dummy = y.new_empty(0, dtype=torch.float32)
    if tiles:
        return rotary.fake_axes(*inputs[:-2], dummy, *inputs[-2:], tiles)
    return direct._axes_fake(y, dummy, inputs[-2:])


def match(draws):
    """Recognize only a single-use, unmodified, 256-offset uniform tail."""
    if (
        not isinstance(draws, Node)
        or draws.target != torch.ops.aten.slice.Tensor
        or len(draws.args) < 3
    ):
        return
    rand, dim, offset, *tail = draws.args
    if (dim, offset) != (0, 256) or draws.kwargs or len(draws.users) != 1:
        return
    if tail and (tail[0] not in (None, 2**63 - 1) or tuple(tail[1:]) not in ((), (1,))):
        return
    if rand.target != prims.random or len(rand.users) != 1 or len(rand.args) != 3:
        return
    shape, lookup, mode = rand.args
    if (
        mode != "rand"
        or len(shape) != 1
        or type(shape[0]) is not int
        or rand.kwargs.get("align_dtype") not in (None, torch.float32)
    ):
        return
    if lookup.target != prims.lookup_seed or len(lookup.users) != 1:
        return
    seeds, index = lookup.args
    if seeds.target != prims.seeds or type(index) is not int:
        return
    return seeds, index, shape[0]


class ProjectionSeeds(ShareGradient):
    """Benchmark-only post-grad pass. Leave all unsupported random sites intact."""

    def __init__(self, roles=("qkv", "o"), *, share_gradient=True):
        super().__init__()
        self.roles = roles
        self.share_gradient = share_gradient

    def __call__(self, graph):
        if self.share_gradient:
            super().__call__(graph)
        for node in list(graph.nodes):
            if node.op != "call_function" or node.kwargs:
                continue
            if node.target == torch.ops.rtx_experimental.h128_rotary_axes.default:
                role, draws = "qkv", node.args[7]
                inputs = [*node.args[:7], *node.args[8:10]]
                tiles = node.args[10] if len(node.args) == 11 else 1
            elif node.target == torch.ops.rtx_experimental.direct_axes.default:
                role, draws = "o", node.args[1]
                if len(node.args[2]) != 2:
                    continue
                inputs = [node.args[0], *node.args[2]]
                tiles = 0
            else:
                continue
            if role not in self.roles or not (found := match(draws)):
                continue
            seeds, index, length = found
            y = inputs[0].meta.get("val")
            if (
                y is None
                or y.dtype != torch.bfloat16
                or any(type(d) is not int for d in y.shape)
            ):
                continue
            if (
                y.ndim != (3 if tiles else 2)
                or y.shape[-1] not in ((2304, 3072) if tiles else (512, 768, 1024))
                or (tiles and y.shape[1] != 512)
                or not (512 <= y.numel() // y.shape[-1] <= 65536)
                or (y.numel() // y.shape[-1]) % 512
                or length != y.numel() // 8 + 256
            ):
                continue
            x = inputs[-2].meta.get("val")
            if (
                x is None
                or x.ndim != 2
                or x.dtype != torch.bfloat16
                or any(type(d) is not int for d in x.shape)
                or x.shape[1] * (3 if tiles else 1) != y.shape[-1]
                or x.shape[0] * y.shape[-1] != y.numel()
            ):
                continue
            node.target = torch.ops.rtx_study.projection_seed.default
            node.args = (inputs, seeds, index, tiles)
            if "eager_input_vals" in node.meta:
                # Preserve layout constraints for the new schema. The former
                # fake arguments describe an FP32 tail, not the seed vector.
                node.meta["eager_input_vals"] = (
                    torch.fx.map_arg(node.args, lambda n: n.meta["val"]),
                    {},
                )
            rand = draws.args[0]
            lookup = rand.args[1]
            for old in (draws, rand, lookup):
                graph.erase_node(old)
            self.counts[role] += 1
            self.counts["bytes"] += length * 4
