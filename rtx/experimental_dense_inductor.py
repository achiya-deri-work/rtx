"""Opt-in Torch 2.15 Inductor scale rounding for direct projections and dense SiTU."""

from collections import Counter

import torch
from torch import Tensor
from torch._inductor import inductor_prims as prims
from torch._inductor.custom_graph_pass import CustomGraphPass, get_hash_for_files

from . import experimental_direct_projection as direct
from . import experimental_situ_eden as dense
from .experimental_situ_inductor import _items, _require, _single, _Skip, _tensor


def _key(seeds, index, device):
    if (
        seeds.device != device
        or seeds.dtype != torch.int64
        or seeds.ndim != 1
        or not seeds.is_contiguous()
        or not 0 <= index < seeds.numel()
    ):
        raise ValueError("Expected the Inductor seed vector")
    return seeds.narrow(0, index, 1).view(torch.int32)


@torch.library.custom_op(
    "rtx_experimental::direct_seed_axes", mutates_args=(), device_types="cuda"
)
def _axes(
    y: Tensor, seeds: Tensor, index: int, sources: list[Tensor], zero_safe: bool = False
) -> list[Tensor]:
    return direct._axes_impl(
        y, _key(seeds, index, y.device), sources, seeded=True, zero_safe=zero_safe
    )


@_axes.register_fake
def _fake_axes(y, seeds, index, sources, zero_safe=False):
    return direct._axes_fake(y, y.new_empty(0, dtype=torch.float32), sources)


@torch.library.custom_op(
    "rtx_experimental::dense_seed_pair", mutates_args=(), device_types="cuda"
)
def _pair(
    first: list[Tensor],
    second: list[Tensor],
    seeds: Tensor,
    index: int,
    start: int,
    other: int,
    gate: bool,
    tile: str,
) -> list[Tensor]:
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_e32 import Seeded
    from .kernels.situ_partner_tile import DenseJoint

    if tile not in dense._JOINT_TILES or len(first) != 6 or len(second) != 6:
        raise ValueError("Expected two dense gradient packs")
    key = _key(seeds, index, first[0].device)

    def bind(values, offset, mode):
        if (
            values[0].device != key.device
            or values[0].data_ptr() % 8
            or not 512 <= offset < 2**31 - values[4].numel()
        ):
            raise ValueError("Invalid dense scale interval or operand")
        return dense._join_spec(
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
            seed_rounder=lambda op: Seeded(op, offset),
        )

    a, m, k, params, out = bind(first, start, "partner_z_gu" if gate else "partner_z")
    b, m2, k2, params2, out2 = bind(second, other, "partner_z")
    launch(
        DenseJoint(a, b, m, k, m2, k2, *dense._JOINT_TILES[tile]),
        m,
        k,
        *params,
        *params2,
    )
    return [*out, *out2]


@_pair.register_fake
def _fake_pair(first, second, seeds, index, start, other, gate, tile):
    return dense._join_pair_fake(
        [*first, seeds],
        [*second, seeds],
        1,
        "gate_up" if gate else "projection",
        "16x16",
        "16x16",
        joint_tile=tile,
    )


def _replace(node, op, args):
    node.target = op._opoverload
    node.args = args
    if "eager_input_vals" in node.meta:
        node.meta["eager_input_vals"] = (
            torch.fx.map_arg(args, lambda n: n.meta["val"]),
            {},
        )


def _seed(rand):
    _require(
        len(rand.args) == 3 and rand.kwargs.get("align_dtype") in (None, torch.float32)
    )
    shape, lookup, mode = rand.args
    _require(
        mode == "rand"
        and len(shape) == 1
        and type(shape[0]) is int
        and 256 < shape[0] < 2**31
        and lookup.target == prims.lookup_seed
        and _single(lookup) is rand
    )
    seeds, index = lookup.args
    _require(
        seeds.target == prims.seeds
        and type(index) is int
        and type(seeds.args[0]) is int
        and 0 <= index < seeds.args[0]
    )
    _tensor(rand, torch.float32, (shape[0],))
    _require(torch.cuda.get_device_capability(rand.meta["val"].device) == (12, 0))
    return seeds, index, shape[0]


def _projection(view, length):
    _require(
        not view.kwargs
        and view.args[1:] in ((0, 256), (0, 256, 2**63 - 1), (0, 256, 2**63 - 1, 1))
    )
    node = _single(view)
    _require(
        node.target == direct._direct_axes._opoverload
        and not node.kwargs
        and len(node.args) == 3
    )
    y, draws, sources = node.args
    _require(draws is view and len(sources) in (0, 2))
    v = y.meta.get("val")
    _require(isinstance(v, Tensor) and v.ndim == 2)
    _tensor(y, torch.bfloat16, tuple(v.shape))
    m, n = v.shape
    _require(
        m % 128 == n % 128 == 0 and 0 < m * n < 2**31 and length == 256 + m * n // 8
    )
    return node, y, sources


def _partners(split, length):
    _require(
        len(split.args) in (2, 3) and not split.kwargs and split.args[2:] in ((), (0,))
    )
    sizes = split.args[1]
    _require(
        isinstance(sizes, (tuple, list))
        and len(sizes) == 5
        and all(type(v) is int and v > 0 for v in sizes)
        and sizes[0] == 512
        and sizes[1] == sizes[2]
        and sizes[3] == sizes[4]
        and sum(sizes) == length
    )
    parts = _items(split, 5)
    _tensor(parts[0], torch.float32, (512,))
    views = [_single(p) for p in parts[1:]]
    specs = []
    # The split order is down dW, down dX, gate dX, gate dW.
    for gate, i, j in ((False, 2, 1), (True, 3, 4)):
        node = _single(views[i - 1])
        _require(
            node is _single(views[j - 1])
            and node.target == dense._join_pair._opoverload
            and not node.kwargs
            and len(node.args) == 9
        )
        first, second, experts, kind, t1, t2, panel, reverse, tile = node.args
        _require(
            (experts, kind, panel, reverse)
            == (1, "gate_up" if gate else "projection", 0, False)
            and t1 in dense._TILES
            and t2 in dense._TILES
            and tile in dense._JOINT_TILES
        )
        for side, idx in ((first, i), (second, j)):
            view = views[idx - 1]
            _require(
                len(side) == 7
                and side[6] is view
                and view.target
                in (torch.ops.aten.view.default, torch.ops.aten.reshape.default)
            )
            tmp = side[4].meta.get("val")
            _require(isinstance(tmp, Tensor) and tmp.ndim == 2)
            _tensor(side[4], torch.bfloat16, tuple(tmp.shape))
            _tensor(view, torch.float32, tuple(tmp.shape))
            _require(tmp.numel() == sizes[idx] and tmp.storage_offset() % 4 == 0)
            q = side[0].meta.get("val")
            _require(
                isinstance(q, Tensor)
                and q.dtype == torch.uint8
                and q.is_contiguous()
                and q.storage_offset() % 8 == 0
            )
        specs.append(
            (node, first[:6], second[:6], sum(sizes[:i]), sum(sizes[:j]), gate, tile)
        )
    return parts, views, specs


class DenseScaleRounding(CustomGraphPass):
    """Generate each scale's original uniform sample inside the packer.

    Use as post_grad_custom_pre_pass for static Torch 2.15 graphs. Each
    family is independently selectable. Counts describe compiler rewrites.
    projection_zero_safe permits signed zeros in the fast dY divide path.
    """

    def __init__(self, *, situ=True, projections=True, projection_zero_safe=False):
        if type(projection_zero_safe) is not bool:
            raise ValueError("Expected a Boolean projection_zero_safe")
        self.projection_zero_safe = projection_zero_safe
        self.situ = situ
        self.projections = projections
        self.counts = Counter()

    def uuid(self):
        return get_hash_for_files(
            (__file__,),
            extra=str(
                (
                    torch.__version__,
                    self.situ,
                    self.projections,
                    self.projection_zero_safe,
                )
            ),
        )

    def __call__(self, graph):
        if torch.__version__.split(".")[:2] != ["2", "15"]:
            return
        for rand in list(graph.nodes):
            if rand.target != prims.random:
                continue
            try:
                reader = _single(rand)
                seeds, index, length = _seed(rand)
                if self.projections and reader.target == torch.ops.aten.slice.Tensor:
                    node, y, sources = _projection(reader, length)
                    _replace(
                        node,
                        _axes,
                        (y, seeds, index, sources, self.projection_zero_safe),
                    )
                    for old in (reader, rand, rand.args[1]):
                        graph.erase_node(old)
                    self.counts["projections"] += 1
                    self.counts["bytes"] += length * 4
                elif (
                    self.situ
                    and reader.target == torch.ops.aten.split_with_sizes.default
                ):
                    parts, views, specs = _partners(reader, length)
                    for node, left, right, *info in specs:
                        _replace(node, _pair, (left, right, seeds, index, *info))
                    # Preserve the same seed ordinal and the first 512 sign draws.
                    rand.args = ([512], *rand.args[1:])
                    for key in ("val", "tensor_meta"):
                        if key in parts[0].meta:
                            rand.meta[key] = parts[0].meta[key]
                    rand.meta.pop("eager_input_vals", None)
                    parts[0].replace_all_uses_with(rand)
                    for old in (*views, *parts, reader):
                        graph.erase_node(old)
                    self.counts["situ"] += 1
                    self.counts["bytes"] += (length - 512) * 4
            except _Skip:
                continue
        graph.lint()
