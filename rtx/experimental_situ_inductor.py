"""Opt-in Torch 2.15 post-grad scheduling for balanced E32 SiTU training."""

import operator
from collections import Counter
from typing import NamedTuple

import torch
from torch import Tensor
from torch._inductor import inductor_prims as prims
from torch._inductor.custom_graph_pass import CustomGraphPass, get_hash_for_files
from torch._inductor.pattern_matcher import stable_topological_sort

from . import experimental_situ_eden as dense
from . import experimental_situ_moe as moe
from .experimental_ms_eden import _launch_paired
from .fp4 import _packed_fp4_view

_POOLS = (4096, 8192, 16384, 32768)
_ROUTED_ROWS = tuple(4 * tokens for tokens in _POOLS)
_CAPACITIES = tuple(rows // 32 for rows in _ROUTED_ROWS)


def e32_schedule(tokens: int) -> moe.SiTUExpertSchedule:
    """Explicit D512 top-four plan for published 16x16 square H128 banks.

    Pass to published_situ_experts or tune_published_situ_preparation. The
    compiler pass is separate so this plan also works as an exact control.
    """
    if type(tokens) is not int or tokens not in _POOLS:
        raise ValueError(f"Expected local tokens in {_POOLS}")
    large = tokens >= 8192
    return moe.SiTUExpertSchedule(
        adjoint="paired_stream" if large else "paired_fma",
        gate="tma" if large else "register",
        z_tile="64x32x128",
        x_tile="64x64x256" if large else "64x32x128",
        dy_tile="64x64x128_parallel" if large else "64x64x256",
        down_tile="16x16",
        gu_tile="16x16",
        pack_scales=True,
        dw_k128=True,
        dx_k128=True,
        dx_panel=0,
        down_peaks=True,
        packed_gather=True,
        scatter_input=True,
        weights_first=True,
        grouped_scales=True,
        scatter_dy=True,
        overlap_scan="gate_cta" if large else "joint_stream",
        joint_scatter=True,
    )


@torch.library.custom_op(
    "rtx_experimental::situ_e32_pack", mutates_args=(), device_types="cuda"
)
def _pack(
    left: list[Tensor],
    right: list[Tensor],
    seeds: Tensor,
    index: int,
    gate: bool,
    tile: str,
) -> list[Tensor]:
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_e32 import Restore, Seeded
    from .kernels.situ_eden import Prepare
    from .kernels.situ_partner_tile import PartnerTile

    if (
        len(left) != 6 + int(not gate)
        or len(right) != 4
        or tile not in moe._REUSE_TILES
    ):
        raise ValueError("Expected both E32 rounding grids")
    q = left[0]
    m = q.shape[0]
    c = m // 32
    if (
        m not in _ROUTED_ROWS
        or q.shape[1] != (256 if gate else 64)
        or left[4].shape != ((8192 if gate else 16384), c // 16)
        or q.data_ptr() % 8
        or left[4].data_ptr() % 8
        or seeds.device != q.device
        or seeds.dtype != torch.int64
        or seeds.ndim != 1
        or not seeds.is_contiguous()
        or not 0 <= index < seeds.numel()
    ):
        raise ValueError("Expected aligned E32 operands and Inductor seeds")
    key = seeds.narrow(0, index, 1).view(torch.int32)
    tmp, peak, f, extra = right
    shape = (m, 16) if gate else (m // 4, 32)
    scalar = ((1,), torch.float32)
    dense._check_buffers(
        q.device,
        right,
        [
            (shape, torch.bfloat16),
            scalar,
            scalar,
            ((m,), torch.float32) if gate else ((m // 4, 4), torch.int64),
        ],
    )
    if tmp.data_ptr() % 8:
        raise ValueError("Unaligned E32 scales")
    # The original split is signs, down dW, down dX, gate dX, gate dW.
    start, other = (512 + 56 * m, 512 + 40 * m) if gate else (512, 512 + 32 * m)
    partner, _, k, params, out = dense._join_spec(
        *left[:6],
        key,
        "partner_z",
        32,
        16,
        True,
        32,
        None if gate else left[6],
        0,
        False,
        16,
        seed_rounder=lambda op: Seeded(op, start),
    )
    grad = Seeded(Prepare("partner_z", *shape, pack_scales=True), other)
    scales = out[2].new_empty((m, shape[1]))
    if gate:
        factors = torch.empty_like(extra)
        kernel = Restore(partner, grad, *((32, 128) if c == 512 else (64, 256)))
        if grad.extra * 128 < m:
            raise ValueError("Incomplete E32 restore grid")
        launch(kernel, m, k, *params, tmp, peak, key, scales, f, extra, factors)
    else:
        factors = f.new_empty(2)
        kernel = PartnerTile(partner, grad, *moe._REUSE_TILES[tile], 4)
        launch(kernel, m, k, *params, extra, tmp, peak, key, scales, factors, f)
    return [*out, scales, factors]


@_pack.register_fake
def _fake_pack(left, right, seeds, index, gate, tile):
    partner = dense._join_fake(*left[:6], seeds, "partner_z", 16, experts=32)
    m = left[0].shape[0]
    return [
        *partner,
        partner[2].new_empty((m, right[0].shape[1])),
        right[2].new_empty(m if gate else 2),
    ]


@torch.library.custom_op(
    "rtx_experimental::situ_e32_pair", mutates_args=(), device_types="cuda"
)
def _pair(
    w: list[Tensor], x: list[Tensor], aux: list[Tensor], mode: str
) -> list[Tensor]:
    from .kernels.situ_e32 import compile_product

    gate = mode == "row_restore"
    if (
        mode not in ("row_restore", "adjoint_paired_stream", "adjoint_paired_fma")
        or len(x) != 5
        or len(aux) != (3 if gate else 6)
    ):
        raise ValueError("Unsupported E32 backward pair")
    m, n, k = (8192, 512, 256) if gate else (16384, 128, 512)
    c = x[0].shape[0] // 32
    if (
        c not in _CAPACITIES
        or x[0].shape != (32 * c, k // 2)
        or x[1].shape != (32 * (512 if gate else 128), k // 2)
    ):
        raise ValueError("Invalid E32 backward geometry")
    device = x[0].device
    dense._check_buffers(
        device,
        w,
        [
            ((m, c // 2), torch.uint8),
            ((32 * n, c // 2), torch.uint8),
            ((m, c // 16), torch.float8_e4m3fn),
            ((32 * n, c // 16), torch.float8_e4m3fn),
            ((2,), torch.float32),
        ],
    )
    if any(t.data_ptr() % 16 for t in w[:4]):
        raise ValueError("Unaligned E32 dW operands")
    if gate and (aux[0].shape != (32, c) or aux[2].shape != (8 * c, 4)):
        raise ValueError("Expected balanced top-four assignments")
    result = []
    with torch.cuda.device(device):
        out = x[0].new_empty((m, n), dtype=torch.bfloat16)
        fn = compile_product("gate" if gate else "down", c)

        def weight():
            fn(
                _packed_fp4_view(w[0]),
                _packed_fp4_view(w[1]),
                w[2].view(m // 128, c // 128, 1024),
                w[3].view(32 * n // 128, c // 128, 1024),
                out,
                w[4],
            )

        def main():
            values = dense._run_product(
                *x,
                [] if gate else aux,
                mode,
                16,
                gate,
                32,
                16,
                not gate,
                True,
                e32=True,
            )
            if gate:
                result.append(moe._reduce(values[0], *aux, False))
            else:
                result.extend(values)

        _launch_paired(main, weight, (*w, out), device, caller_first=True)
    return [out, *result]


@_pair.register_fake
def _fake_pair(w, x, aux, mode):
    if mode == "row_restore":
        return [
            x[0].new_empty((8192, 512), dtype=torch.bfloat16),
            x[0].new_empty((aux[2].shape[0], 512), dtype=torch.bfloat16),
        ]
    return [
        x[0].new_empty((16384, 128), dtype=torch.bfloat16),
        *dense._product_fake(*x, aux, mode, 16, False, 32, 16, True),
    ]


class _Skip(Exception):
    """The graph does not have the exact schedule and data dependencies."""


def _require(ok):
    if not ok:
        raise _Skip


def _items(node, count):
    _require(
        len(node.users) == count
        and all(u.target == operator.getitem for u in node.users)
    )
    by_index = {u.args[1]: u for u in node.users}
    _require(set(by_index) == set(range(count)))
    return [by_index[i] for i in range(count)]


def _single(node):
    _require(len(node.users) == 1)
    return next(iter(node.users))


def _tensor(node, dtype, shape):
    value = node.meta.get("val")
    _require(
        isinstance(value, Tensor)
        and value.dtype == dtype
        and value.is_cuda
        and all(type(d) is int for d in value.shape)
        and tuple(value.shape) == shape
        and value.is_contiguous()
    )


class _Bank(NamedTuple):
    bank: torch.fx.Node
    scales: list[torch.fx.Node]
    dw: torch.fx.Node
    dx: torch.fx.Node
    aux: list[torch.fx.Node]
    outputs: list[torch.fx.Node]
    slot: torch.fx.Node | None
    restore: list[torch.fx.Node]
    extra: torch.fx.Node


def _match_bank(first, second, gate, m):
    # Fully recognize both banks before mutating either one. A shared seed
    # may only be shortened if all four scale grids can be reconstructed.
    bank = _single(first)
    _require(
        _single(second) is bank
        and bank.target == moe._reuse_pack._opoverload
        and not bank.kwargs
        and len(bank.args) == 7
    )
    left, right, e, which, native, tile, reverse = bank.args
    _require(
        (e, which, native, reverse) == (32, gate, True, False)
        and tile in moe._REUSE_TILES
        and len(left) == 7 + int(not gate)
        and len(right) == 4 + int(not gate)
        and left[6] is first
        and right[2] is second
    )
    shapes = ((8192 if gate else 16384, m // 512), (m, 16) if gate else (m // 4, 32))
    for grid, view, shape in zip(
        (left[4], right[0]), (first, second), shapes, strict=True
    ):
        _tensor(grid, torch.bfloat16, shape)
        _tensor(view, torch.float32, shape)
    _tensor(left[0], torch.uint8, (m, 256 if gate else 64))
    sc = _items(bank, 6)
    dw, dx = _single(sc[0]), _single(sc[4])
    _require(
        all(
            op.target == dense._product._opoverload and not op.kwargs for op in (dw, dx)
        )
    )
    _require(
        dw.args[6:]
        == (("plain", 16, True, 32, 16) if gate else ("plain", 16, True, 32))
        and not dw.args[5]
        and dw.args[1:5] == (sc[0], sc[2], sc[1], sc[3])
        and dx.args[2] is sc[4]
        and all(_single(s) is dw for s in sc[:4])
    )
    _tensor(dw.args[0], torch.uint8, (8192 if gate else 16384, m // 64))
    _tensor(dx.args[0], torch.uint8, (m, 128 if gate else 256))
    out = _items(dw, 1)
    slot = None
    restore = []
    if gate:
        _require(dx.args[6:] == ("row_restore", 16, True, 32, 16) and not dx.args[5])
        (slot,) = _items(dx, 1)
        reduce = _single(slot)
        _require(
            reduce.target == moe._reduce._opoverload
            and not reduce.kwargs
            and len(reduce.args) == 5
            and reduce.args[0] is slot
            and reduce.args[4] is False
        )
        div = dx.args[4]
        _require(div.target == torch.ops.aten.div.Tensor and _single(div) is dx)
        mul, r = div.args
        _require(mul.target == torch.ops.aten.mul.Tensor and _single(mul) is div)
        lo, hi = mul.args
        _require(
            lo.target == hi.target == torch.ops.aten.select.int
            and lo.args == (sc[5], 0, 0)
            and hi.args == (sc[5], 0, 1)
            and len(sc[5].users) == 2
            and _single(lo) is mul
            and _single(hi) is mul
        )
        _tensor(r, torch.float32, (m,))
        aux = list(reduce.args[1:4])
        _tensor(aux[0], torch.int64, (32, m // 32))
        _tensor(aux[2], torch.int64, (m // 4, 4))
        out.append(reduce)
        restore = [div, mul, lo, hi]
        extra = r
    else:
        _require(
            dx.args[6] in ("adjoint_paired_stream", "adjoint_paired_fma")
            and dx.args[7:] == (16, False, 32, 16, True)
            and len(dx.args[5]) == 6
            and dx.args[4] is sc[5]
            and _single(sc[5]) is dx
        )
        aux = list(dx.args[5])
        extra = right[4]
        _tensor(extra, torch.int64, (m // 4, 4))
        out.extend(_items(dx, 5))
    return _Bank(bank, sc, dw, dx, aux, out, slot, restore, extra)


def _match(split):
    _require(
        len(split.args) in (2, 3) and not split.kwargs and split.args[2:] in ((), (0,))
    )
    rand, sizes = split.args[:2]
    _require(
        isinstance(sizes, (list, tuple))
        and len(sizes) == 5
        and all(type(v) is int for v in sizes)
    )
    m = sizes[1] // 32
    _require(m in _ROUTED_ROWS and list(sizes) == [512, 32 * m, 8 * m, 16 * m, 16 * m])
    _require(
        isinstance(rand, torch.fx.Node)
        and rand.target == prims.random
        and _single(rand) is split
        and rand.kwargs.get("align_dtype") in (None, torch.float32)
        and len(rand.args) == 3
    )
    shape, lookup, mode = rand.args
    _require(
        mode == "rand"
        and len(shape) == 1
        and type(shape[0]) is int
        and list(shape) == [sum(sizes)]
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
    _tensor(rand, torch.float32, (sum(sizes),))
    _require(torch.cuda.get_device_capability(rand.meta["val"].device) == (12, 0))
    parts = _items(split, 5)
    views = [_single(p) for p in parts[1:]]
    _require(
        all(
            n.target in (torch.ops.aten.reshape.default, torch.ops.aten.view.default)
            for n in views
        )
    )
    down = _match_bank(views[0], views[1], False, m)
    gate = _match_bank(views[3], views[2], True, m)
    _require(down.extra is gate.aux[2])
    return seeds, index, parts, views, down, gate


def _rewrite(graph, match, seeds, index):
    bank, sc, dw, dx, aux, out, slot, restore, extra = match
    gate = slot is not None
    left, right = bank.args[:2]
    args = (
        list(left[:6] + left[7:]),
        [right[0], right[1], right[3], extra],
        seeds,
        index,
        gate,
        bank.args[5],
    )
    bank.target = _pack._opoverload
    bank.args = args
    bank.meta.pop("eager_input_vals", None)
    if gate:
        div = restore[0]
        sc[5].meta["val"] = div.meta["val"]
        bank.meta["val"] = [*bank.meta["val"][:5], div.meta["val"]]
    with graph.inserting_before(dx):
        pair = graph.call_function(
            _pair._opoverload,
            (list(dw.args[:5]), [*dx.args[:4], sc[5]], aux, dx.args[6]),
        )
        pair.meta["val"] = [o.meta["val"] for o in out]
        for i, old in enumerate(out):
            item = graph.call_function(operator.getitem, (pair, i))
            item.meta["val"] = old.meta["val"]
            old.replace_all_uses_with(item)
    if gate:
        out = [*out, slot]
    for old in (*out, dx, dw, *restore):
        graph.erase_node(old)


def _reuse_gradient(graph, pack):
    """Elide only a BF16 promotion shared by the two E32 gradient packers."""
    cast = torch.ops.prims.convert_element_type.default
    _require(len(pack.args) == 4 and not pack.kwargs)
    promoted = pack.args[0]
    _require(
        promoted.target == cast
        and promoted.args[1:] == (torch.float32,)
        and not promoted.kwargs
        and len(promoted.users) == 2
    )
    source = promoted.args[0]
    _tensor(source, torch.bfloat16, (8192, 512))
    _tensor(promoted, torch.float32, (8192, 512))
    shared = next(u for u in promoted.users if u is not pack)
    _require(
        shared.target == cast
        and shared.args[1:] == (torch.bfloat16,)
        and not shared.kwargs
    )
    _tensor(shared, torch.bfloat16, (8192, 512))
    dual = _single(shared)
    _require(dual.target == dense._dual_peaks._opoverload and dual.args[0] is shared)
    pack.replace_input_with(promoted, source)
    dual.replace_input_with(shared, source)
    graph.erase_node(shared)
    graph.erase_node(promoted)


class E32SiTUBackward(CustomGraphPass):
    """Opt-in Torch 2.15 post-grad pass. Unsupported sites stay unchanged.

    Pass an instance to torch.compile as options["post_grad_custom_pre_pass"]
    with fullgraph=True and dynamic=False. Counts describe compilation only.
    With reuse_dy=True, the E32 8K parallel pack and shared SiTU consume
    the same original BF16 gradient when the two conversions are redundant.
    Leave graph_cast off for this pass to see the FP32 promotion.
    """

    def __init__(self, *, reuse_dy=False):
        self.reuse_dy = reuse_dy
        self.reused = 0
        self.counts = Counter()

    def uuid(self):
        # Graph cache hits bypass the pass and resolve the registered ops by name.
        return get_hash_for_files(
            (__file__,), extra=str((torch.__version__, self.reuse_dy))
        )

    def __call__(self, graph):
        if torch.__version__.split(".")[:2] != ["2", "15"]:
            return
        changed = False
        for split in list(graph.nodes):
            if split.target != torch.ops.aten.split_with_sizes.default:
                continue
            try:
                seeds, index, parts, views, down, gate = _match(split)
            except _Skip:
                continue
            _rewrite(graph, gate, seeds, index)
            _rewrite(graph, down, seeds, index)
            rand = split.args[0]
            self.counts["bytes"] += 4 * (sum(split.args[1]) - 512)
            self.counts.update(("routed", "down", "gate"))
            rand.args = ([512], *rand.args[1:])
            for key in ("val", "tensor_meta"):
                if key in parts[0].meta:
                    rand.meta[key] = parts[0].meta[key]
            rand.meta.pop("eager_input_vals", None)
            parts[0].replace_all_uses_with(rand)
            for old in (*views, *parts, split):
                graph.erase_node(old)
            changed = True
        if self.reuse_dy:
            for pack in list(graph.nodes):
                if pack.target == moe._parallel_dy._opoverload:
                    try:
                        _reuse_gradient(graph, pack)
                    except _Skip:
                        continue
                    self.reused += 1
                    changed = True
        if changed:
            stable_topological_sort(graph)
            graph.lint()
