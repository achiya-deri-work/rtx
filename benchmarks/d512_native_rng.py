"""Native Torch rand stream in paired dense SiTU and D512 projection packing."""

from collections import Counter
from functools import partial

import torch
from torch import Tensor

from rtx import experimental_direct_projection as direct
from rtx.kernels.eden_direct import RoundAxes, RoundBoth
from rtx.kernels.situ_partner_tile import DenseJoint

from . import d512_rotary as rotary
from . import situ_partner_rng as pair
from . import tail_prenorm_dw as dw
from .situ_native_draw import NativeRound, thread_count


def key_for(buffer, x, signs):
    dw._check_buffers(x.device, [buffer], [((signs + 4,), torch.float32)])
    return buffer[signs:].view(torch.int32)


@torch.library.custom_op("rtx_study::native_situ", mutates_args=(), device_types="cuda")
def situ(
    first: list[Tensor],
    second: list[Tensor],
    length: int,
    start: int,
    other: int,
    gate: bool,
    tile: str,
) -> list[Tensor]:
    if tile not in pair.dense._JOINT_TILES or len(first) != 7 or len(second) != 7:
        raise ValueError("Expected dense paired tiles")
    x = first[0]
    key = key_for(first[6], x, 512)
    if (
        not 512 < length < 2**31
        or not 512 <= start <= length - first[4].numel()
        or not 512 <= other <= length - second[4].numel()
        or x.data_ptr() % 8
        or second[0].data_ptr() % 8
    ):
        raise ValueError("Invalid scale slices or alignment")
    bind = partial(
        pair.join,
        experts=1,
        rounder=partial(NativeRound, threads=thread_count(x.device, length)),
        seed_words=4,
    )
    a, m, k, params, out = bind(
        first, key, start, mode="partner_z_gu" if gate else "partner_z"
    )
    b, m2, k2, params2, out2 = bind(second, key, other, mode="partner_z")
    op = DenseJoint(a, b, m, k, m2, k2, *pair.dense._JOINT_TILES[tile])
    dw.launch(op, m, k, *params, *params2)
    return [*out, *out2]


@situ.register_fake
def fake_situ(first, second, length, start, other, gate, tile):
    return pair.fake(first, second, 0, start, other, gate, tile, 1)


@torch.library.custom_op(
    "rtx_study::native_projection", mutates_args=(), device_types="cuda"
)
def projection(inputs: list[Tensor], buffer: Tensor, kind: str) -> list[Tensor]:
    x, w, y, *others = inputs
    m, d = x.shape
    n = d if kind == "o" else 3 * d
    if d != 512 or m % 512 or not 512 <= m <= 32768:
        raise ValueError("Expected the D512 training geometry")
    dw._check_sm12x(x.device)
    key = key_for(buffer, x, 0)
    length = m * n // 8 + 256
    threads = thread_count(x.device, length)
    if kind == "o":
        dw._check_buffers(
            x.device,
            [x, w, y],
            [
                ((m, d), torch.bfloat16),
                ((d, d), torch.bfloat16),
                ((m, d), torch.bfloat16),
            ],
        )
        x, w = (t if t.data_ptr() % 32 == 0 else t.clone() for t in (x, w))
        y = y if y.data_ptr() % 16 == 0 else y.clone()
    else:
        g, inv, *rest = others
        if kind == "qkv":
            dw._validate(x, g, inv, w, y, rest, False)
        elif kind == "rotary":
            dw._inputs(x, g, inv)
            dw._check_buffers(
                x.device,
                [w, y],
                [((n, d), torch.bfloat16), ((m // 512, 512, n), torch.bfloat16)],
            )
            if w.data_ptr() % 32:
                raise ValueError("Expected aligned QKV weights")
        else:
            raise ValueError("Unknown projection")
    if kind == "rotary":
        qx, tx, qw, tw, peaks, part = rotary.transform(y, *rest, rows=16)
    else:
        dummy = buffer.new_empty(128)
        qx, tx, qw, tw, peaks = dw._dual_peaks_fake(y, dummy, dummy)
        dw.launch(
            dw.DualGradient(True, False),
            m,
            n,
            y,
            dummy,
            dummy,
            qx,
            tx,
            qw,
            tw,
            peaks.new_empty(2 * m * n // 4096),
            peaks,
        )
    ax, aw = (t.new_empty(t.shape, dtype=torch.float8_e4m3fn) for t in (tx, tw))
    fx, fw = peaks.new_empty(2), peaks.new_empty(2)
    rnd = RoundBoth(
        *(
            NativeRound(
                dw.prepare("partner_z", *t.shape, pack_scales=True), off, threads
            )
            for t, off in ((tx, 256), (tw, 256 + tx.numel()))
        )
    )
    tail = (tx, tw, *peaks.split(1), key, key, ax, aw, fx, fw)
    wt, wa = dw._alloc(w, d, n)
    if kind == "o":
        xt, xa = dw._alloc(x, d, m)
        dw.launch(RoundAxes(rnd), m, d, x, w, xt, xa, wt, wa, *tail)
        return [qx, ax, qw, aw, fx, fw, xt, xa, wt, wa]
    # The D512 dW path has already packed the restored input. In saved
    # mode NVColumns never touches its two X transpose output arguments.
    dw.launch(dw.NVColumns(rnd, "saved"), m, d, x, g, inv, qx, ax, w, wt, wa, *tail)
    return [qx, ax, qw, aw, fx, fw, wt, wa] + ([part] if kind == "rotary" else [])


@projection.register_fake
def fake_projection(inputs, buffer, kind):
    x, w, y, *others = inputs
    if kind == "o":
        return direct._axes_fake(y, buffer, [x, w])
    g, inv, *rest = others
    if kind == "qkv":
        return dw._nv_fake(x, g, inv, w, y, rest, buffer)
    return rotary.fake_axes(x, g, inv, w, y, *rest, buffer)


def replace(node, target, args):
    node.target = target
    node.args = args
    node.kwargs = {}
    if "eager_input_vals" in node.meta:
        node.meta["eager_input_vals"] = (
            torch.fx.map_arg(args, lambda n: n.meta["val"]),
            {},
        )


def rewrite_draw(node, n, signs):
    val = node.meta["val"]
    replace(node, torch.ops.rtx_study.native_draw.default, (n, signs, val.device))
    node.meta["val"] = val.new_empty(signs + 4)
    node.meta.pop("tensor_meta", None)


def match_projection(view):
    if (
        view.target != torch.ops.aten.slice.Tensor
        or view.kwargs
        or view.args[1:] != (0, 256, 2**63 - 1)
        or len(view.users) != 1
    ):
        return
    node = next(iter(view.users))
    if node.kwargs:
        return
    if node.target == torch.ops.rtx_experimental.direct_axes.default:
        y, u, sources = node.args
        if len(sources) != 2:
            return
        x, w = sources
        return node, "o", [x, w, y], u
    if node.target == torch.ops.rtx_experimental.study_qkv_nv_axes.default:
        x, g, inv, w, y, packed, u = node.args
        if len(packed) == 2:
            return node, "qkv", [x, w, y, g, inv, *packed], u
    if node.target == torch.ops.rtx_experimental.d512_rotary_pack.default:
        x, g, inv, w, y, *rest, u = node.args
        return node, "rotary", [x, w, y, g, inv, *rest], u


class NativeDraws:
    def __init__(self, roles=("o", "qkv", "rotary", "situ")):
        self.roles = roles
        self.counts = Counter()

    def __call__(self, graph):
        for rand in list(graph.nodes):
            if rand.target != torch.ops.aten.rand.default or len(rand.users) != 1:
                continue
            val = rand.meta.get("val")
            if (
                val is None
                or val.dtype != torch.float32
                or val.ndim != 1
                or not val.is_cuda
                or type(val.shape[0]) is not int
                or rand.kwargs.get("pin_memory")
            ):
                continue
            n = val.numel()
            view = next(iter(rand.users))
            if found := match_projection(view):
                node, kind, inputs, u = found
                if u is not view or kind not in self.roles:
                    continue
                x = inputs[0].meta.get("val")
                y = inputs[2].meta.get("val")
                if (
                    x is None
                    or y is None
                    or x.dtype != torch.bfloat16
                    or y.dtype != torch.bfloat16
                    or any(type(d) is not int for d in y.shape)
                ):
                    continue
                shape = x.shape
                if (
                    len(shape) != 2
                    or any(type(x) is not int for x in shape)
                    or shape[1] != 512
                    or shape[0] not in (4096, 8192, 16384, 32768)
                    or n != 256 + y.numel() // 8
                    or n != 256 + shape[0] * 64 * (1 if kind == "o" else 3)
                ):
                    continue
                rewrite_draw(rand, n, 0)
                replace(
                    node,
                    torch.ops.rtx_study.native_projection.default,
                    (inputs, rand, kind),
                )
                graph.erase_node(view)
                self.counts[kind] += 1
                self.counts["bytes"] += (n - 4) * 4
            elif (
                view.target == torch.ops.aten.split_with_sizes.default
                and "situ" in self.roles
            ):
                if (
                    view.kwargs
                    or view.args[2:] not in ((), (0,))
                    or len(view.users) != 5
                ):
                    continue
                sizes = view.args[1]
                if (
                    len(sizes) != 5
                    or any(type(d) is not int or d <= 0 for d in sizes)
                    or sizes[0] != 512
                    or sum(sizes) != n
                    or n >= 2**31
                ):
                    continue
                grids = pair.grids(view, sizes, ("shared",))
                if not grids:
                    continue
                parts, uses, _ = grids
                rewrite_draw(rand, n, 512)
                first = parts[0]
                replace(first, torch.ops.aten.slice.Tensor, (rand, 0, 0, 512))
                for (node, gate, tile, _), _offset in uses.values():
                    if node.target == torch.ops.rtx_study.native_situ.default:
                        continue
                    a, b = map(list, node.args[:2])
                    left, right = uses[a[6]][1], uses[b[6]][1]
                    a[6] = b[6] = rand
                    replace(
                        node,
                        torch.ops.rtx_study.native_situ.default,
                        (a, b, n, left, right, gate, tile),
                    )
                for use in uses:
                    graph.erase_node(use)
                for i in range(1, 5):
                    graph.erase_node(parts[i])
                graph.erase_node(view)
                self.counts["situ"] += 1
                self.counts["bytes"] += (n - 516) * 4
