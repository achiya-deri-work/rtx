"""Keep the 512 SiTU sign draws, reconstruct four scale grids by original index.

The graph transformation targets paired training backwards.
All copies of a routed token share one rounding decision.
Each partner consumes its original slice from the same split as its signs.
"""

import operator

import torch
from torch import Tensor
from torch._inductor import inductor_prims as prims

from rtx import experimental_situ_eden as dense
from rtx import experimental_situ_moe as routed
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_eden import Prepare
from rtx.kernels.situ_partner_tile import DenseJoint, PartnerTile

from .situ_axis_rng import Inline
from .situ_projection_rng import ProjectionSeeds


class Partner(Inline):
    def __init__(self, base, offset):
        Prepare.__init__(self, *base._compile_key)
        self.offset = offset
        self._compile_key = (*self._compile_key, offset)


def join(args, key, offset, experts, mode, *, rounder=Partner, seed_words=2):
    return dense._join_spec(
        *args[:6],
        key,
        mode,
        16 if experts == 1 else 32,
        16,
        True,
        experts,
        args[7] if len(args) == 8 else None,
        0,
        False,
        16,
        seed_rounder=lambda op: rounder(op, offset),
        seed_words=seed_words,
    )


def check_key(seeds, index, device):
    if (
        seeds.device != device
        or seeds.dtype != torch.int64
        or seeds.ndim != 1
        or not seeds.is_contiguous()
        or not 0 <= index < seeds.numel()
    ):
        raise ValueError("Expected the original Inductor seed vector")
    return seeds.narrow(0, index, 1).view(torch.int32)


@torch.library.custom_op(
    "rtx_study::partner_seed", mutates_args=(), device_types="cuda"
)
def partner_seed(
    first: list[Tensor],
    second: list[Tensor],
    index: int,
    start: int,
    other: int,
    gate: bool,
    tile: str,
    experts: int,
) -> list[Tensor]:
    sparse = experts > 1
    q = first[0]
    if (
        len(first) != 7 + int(sparse and not gate)
        or len(second) != (4 + int(not gate) if sparse else 7)
        or start < 512
        or other < 512
        or q.data_ptr() % 8
        or q.device != second[0].device
    ):
        raise ValueError("Expected complete partner pairs")
    key = check_key(first[6], index, q.device)
    a, m, k, params, out = join(
        first,
        key,
        start,
        experts,
        "partner_z_gu" if gate and not sparse else "partner_z",
    )
    if not sparse:
        if second[0].data_ptr() % 8 or tile not in dense._JOINT_TILES:
            raise ValueError("Expected the dense 64-row transpose")
        b, m2, k2, params2, out2 = join(second, key, other, 1, "partner_z")
        op = DenseJoint(a, b, m, k, m2, k2, *dense._JOINT_TILES[tile])
        launch(op, m, k, *params, *params2)
        return [*out, *out2]
    tmp, peak, _, factor, *scatter = second
    rows, groups = tmp.shape
    dense._aligned(rows, groups * 16)
    width = first[4].shape[0] // experts
    routes = scatter[0].shape[1] if scatter else 0
    if (
        (scatter and not 1 <= routes <= 8)
        or m != rows * (routes or 1)
        or m * groups * 16 >= 2**31
    ):
        raise ValueError("Invalid scatter geometry")
    expected = (rows, width // 16)
    if tmp.shape != expected or tmp.data_ptr() % 8 or tile not in routed._REUSE_TILES:
        raise ValueError("Expected H128 gradient scales")
    scalar = ((1,), torch.float32)
    dense._check_buffers(
        q.device, [tmp, peak, factor], [(expected, torch.bfloat16), scalar, scalar]
    )
    if scatter:
        dense._check_buffers(q.device, scatter, [((rows, routes), torch.int64)])
    dst = out[2].new_empty((m, groups) if scatter else tmp.shape)
    f = factor.new_empty(2)
    op = PartnerTile(a, Inline(tmp, other), *routed._REUSE_TILES[tile], routes)
    launch(op, m, k, *params, *scatter, tmp, peak, key, dst, f, factor)
    return [*out, dst, f]


@partner_seed.register_fake
def fake(first, second, index, start, other, gate, tile, experts):
    if experts > 1:
        return routed._reuse_pack_fake(first, second, experts, gate, True, tile, False)
    return dense._join_pair_fake(
        first,
        second,
        1,
        "gate_up" if gate else "projection",
        "16x16",
        "16x16",
        joint_tile=tile,
    )


def consumer(view):
    if (
        view.target not in (torch.ops.aten.reshape.default, torch.ops.aten.view.default)
        or len(view.users) != 1
    ):
        return
    node = next(iter(view.users))
    if node.kwargs:
        return
    if node.target == torch.ops.rtx_experimental.situ_join_pair.default:
        if len(node.args) != 9:
            return
        _, _, experts, kind, t1, t2, panel, reverse, tile = node.args
        if (
            (experts, t1, panel, reverse) != (1, "16x16", 0, False)
            or t2 not in ("16x16", "32x16")
            or kind not in ("gate_up", "projection")
            or tile not in dense._JOINT_TILES
        ):
            return
        return node, kind == "gate_up", tile, experts
    if node.target == torch.ops.rtx_experimental.situ_reuse_pack.default:
        if len(node.args) != 7:
            return
        _, _, experts, gate, native, tile, reverse = node.args
        if (
            type(experts) is not int
            or experts <= 1
            or not native
            or reverse
            or tile not in routed._REUSE_TILES
        ):
            return
        return node, gate, tile, experts


def recognize(split, roles):
    if split.target != torch.ops.aten.split_with_sizes.default or len(split.users) != 5:
        return
    rand, sizes, *dim = split.args
    if (
        dim not in ([], [0])
        or split.kwargs
        or rand.target != prims.random
        or len(rand.users) != 1
    ):
        return
    if (
        len(sizes) != 5
        or any(type(x) is not int or x <= 0 for x in sizes)
        or sizes[0] != 512
    ):
        return
    shape, lookup, mode = rand.args
    if (
        mode != "rand"
        or list(shape) != [sum(sizes)]
        or lookup.target != prims.lookup_seed
        or len(lookup.users) != 1
        or rand.kwargs.get("align_dtype") not in (None, torch.float32)
    ):
        return
    seeds, idx = lookup.args
    if seeds.target != prims.seeds or type(idx) is not int:
        return
    found = grids(split, sizes, roles)
    if found:
        return seeds, idx, *found


def grids(split, sizes, roles):
    if any(u.target != operator.getitem for u in split.users):
        return
    parts = {u.args[1]: u for u in split.users}
    if set(parts) != set(range(5)):
        return
    consumers = {}
    for i in range(1, 5):
        if len(parts[i].users) != 1:
            return
        view = next(iter(parts[i].users))
        spec = consumer(view)
        if not spec:
            return
        node, gate, _tile, experts = spec
        sparse = experts > 1
        role = "routed" if sparse else "shared"
        if role not in roles or gate != (i >= 3):
            return
        left, right = node.args[:2]
        if len(left) != 7 + int(sparse and not gate) or len(right) != (
            4 + int(not gate) if sparse else 7
        ):
            return
        # Verify each logical scale grid before redirecting the original RNG
        # counters. dW and dX can use different numbers of tokens.
        if view is left[6]:
            grid = left[4]
        elif view is right[2 if sparse else 6]:
            grid = right[0 if sparse else 4]
        else:
            return
        tmp, draws = grid.meta.get("val"), view.meta.get("val")
        if (
            tmp is None
            or draws is None
            or tmp.ndim != 2
            or any(type(d) is not int for d in (*tmp.shape, *draws.shape))
        ):
            return
        if (
            draws.shape != tmp.shape
            or tmp.numel() != sizes[i]
            or not draws.is_contiguous()
            or draws.dtype != torch.float32
            or tmp.dtype != torch.bfloat16
        ):
            return
        consumers[view] = (spec, sum(sizes[:i]))
    if (
        len({s[0] for s, _ in consumers.values()}) != 2
        or len({s[3] for s, _ in consumers.values()}) != 1
        or sum(sizes) >= 2**31
    ):
        return
    return parts, consumers, role


class TrainingSeeds(ProjectionSeeds):
    def __call__(self, graph):
        super().__call__(graph)
        for split in list(graph.nodes):
            found = recognize(split, self.roles)
            if found is None:
                continue
            seeds, idx, parts, consumers, role = found
            # Keep the original RNG site and seed number. Only the sign slice
            # is materialized. Each rounding CTA reconstructs the old counters.
            rand = split.args[0]
            for (node, gate, tile, experts), _offset in consumers.values():
                if node.target == torch.ops.rtx_study.partner_seed.default:
                    continue
                first, second = map(list, node.args[:2])
                j = 2 if experts > 1 else 6
                start = consumers[first[6]][1]
                other = consumers[second[j]][1]
                first[6] = second[j] = seeds
                node.target = torch.ops.rtx_study.partner_seed.default
                node.args = (first, second, idx, start, other, gate, tile, experts)
                if "eager_input_vals" in node.meta:
                    node.meta["eager_input_vals"] = (
                        torch.fx.map_arg(node.args, lambda n: n.meta["val"]),
                        {},
                    )
            self.counts[role] += 1
            self.counts["bytes"] += 4 * (sum(split.args[1]) - 512)
            rand.args = ([512], *rand.args[1:])
            for k in ("val", "tensor_meta"):
                if k in parts[0].meta:
                    rand.meta[k] = parts[0].meta[k]
            rand.meta.pop("eager_input_vals", None)
            parts[0].replace_all_uses_with(rand)
            for view in consumers:
                graph.erase_node(view)
            for part in parts.values():
                graph.erase_node(part)
            graph.erase_node(split)
