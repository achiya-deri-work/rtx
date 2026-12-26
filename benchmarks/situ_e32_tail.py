"""E32 two-branch backward after both gradient maxima are known.

                         +-> dX scales * W-column -> slot dX -> token dX
derivative -> peaks -> round
                         +-> RHT16(X) -> gate/up dW
Each 64-row input tile belongs to one expert. Its original signed FP4
values travel through the unchanged CTA-local transpose buffer. One CTA
owns an entire tile, and the barrier precedes all transposed reads.
Scale buffers belong to the caller stream until the fork. The side stream
owns the transposed X until dW completes. Join before returning either
gradient, including on graph capture and exceptions.
"""

import operator
from unittest.mock import patch

import torch
from torch import Tensor
from torch._inductor.pattern_matcher import stable_topological_sort

from rtx import experimental_situ_eden as dense
from rtx.experimental_ms_eden import _launch_paired
from rtx.experimental_situ_moe import _reduce, _reduce_fake
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_eden import prepare

from . import screen_situ_e32 as screen
from . import situ_backward_order
from .situ_axis_pairs import weight_op
from .situ_early_x import Early, Inline, Late, check_key, late_fake


@torch.library.custom_op("rtx_study::e32_round", mutates_args=(), device_types="cuda")
def rounds(
    tx: Tensor,
    mx: Tensor,
    tw: Tensor,
    mw: Tensor,
    seeds: Tensor,
    outer: Tensor,
    f: Tensor,
    index: int,
    start: int,
    other: int,
) -> list[Tensor]:
    key = check_key(seeds, index, tx.device)
    scalar = ((1,), torch.float32)
    n = tx.shape[0]
    if n not in (16384, 32768) or min(start, other) < 512:
        raise ValueError("Unexpected E32 gate geometry")
    dense._check_buffers(
        tx.device,
        [tx, mx, tw, mw, outer, f],
        [
            ((n, 16), torch.bfloat16),
            scalar,
            ((8192, n // 512), torch.bfloat16),
            scalar,
            scalar,
            scalar,
        ],
    )
    sw, fw, sx, fx = late_fake(tx, mx, tw, mw, seeds, outer, f, index, start, other)
    launch(
        Late(Inline(tw, start), Inline(tx, other)),
        n,
        256,
        tx,
        mx,
        tw,
        mw,
        key,
        outer,
        f,
        sx,
        fx,
        sw,
        fw,
    )
    return [sw, fw, sx, fx]


rounds.register_fake(late_fake)


@torch.library.custom_op("rtx_study::e32_fork", mutates_args=(), device_types="cuda")
def fork(
    x: list[Tensor],
    w: list[Tensor],
    saved: list[Tensor],
    routes: list[Tensor],
    variant: str,
) -> list[Tensor]:
    mode, cols, threads = variant.split("_")
    cols, threads = int(cols), int(threads)
    n = saved[0].shape[0]
    if (
        mode not in ("dx", "dw", "serial", "split", "join")
        or n not in (16384, 32768)
        or len(x) != 5
        or len(w) != 3
        or len(routes) != 3
    ):
        raise ValueError("Expected paired E32 products")
    q = saved[0]
    dense._check_buffers(
        q.device,
        saved,
        [
            ((n, 256), torch.uint8),
            ((n, 32), torch.float8_e4m3fn),
            ((1,), torch.float32),
            ((128,), torch.float32),
        ],
    )
    if q.data_ptr() % 8:
        raise ValueError("Expected aligned expert input")
    p = prepare(
        "partner_z",
        cols=32,
        vpl=16,
        segment=n // 32,
        rotation_size=16,
        static_width=512,
    )
    op = Early(p, None, cols, threads)
    qt, st = dense._alloc(q, 16384, n // 32)
    out = q.new_empty((8192, 512), dtype=torch.bfloat16)
    dw = weight_op([w[0], qt, w[1], st, w[2]], out)
    results = []

    def dx():
        value = dense._product(*x, [], "row_restore", 16, True, 32, 16)[0]
        results.append(_reduce(value, *routes, False))

    def pack():
        launch(op, n, 512, *saved, qt, st)

    def both():
        pack()
        dw()

    live = (*saved, qt, st, *w, out)
    if mode == "serial":
        dx()
        both()
    elif mode == "join":
        pack()
        _launch_paired(dx, dw, live, q.device, caller_first=True)
    elif mode == "split":
        _launch_paired(dx, pack, live, q.device, caller_first=True)
        dw()
    else:
        _launch_paired(dx, both, live, q.device, caller_first=mode == "dx")
    return [*results, out]


@fork.register_fake
def fake(x, w, saved, routes, variant):
    scratch = dense._product_fake(*x, [], "row_restore", 16, True, 32, 16)[0]
    return [
        _reduce_fake(scratch, *routes, False),
        x[0].new_empty((8192, 512), dtype=torch.bfloat16),
    ]


@torch.library.custom_op("rtx_study::e32_joined", mutates_args=(), device_types="cuda")
def joined(
    x: list[Tensor], w: list[Tensor], routes: list[Tensor], variant: str
) -> list[Tensor]:
    from .situ_dx_tail import reducer

    mode, width, threads = variant.split("_")
    width, threads = int(width), int(threads)
    if (
        mode not in ("x", "w", "row", "weight", "first", "last", "mid")
        or width not in (0, 4, 8, 16, -16)
        or threads not in (64, 128, 256)
    ):
        raise ValueError("Unexpected tail mode")
    n = x[0].shape[0]
    ids, weights, inv = routes
    if (
        n not in (16384, 32768)
        or ids.shape != (32, n // 32)
        or inv.shape != (n // 4, 4)
    ):
        raise ValueError("Expected full balanced E32 k4")
    out = x[0].new_empty((8192, 512), dtype=torch.bfloat16)
    dw = weight_op(w, out)
    results = []

    def project():
        return dense._product(*x, [], "row_restore", 16, True, 32, 16)[0]

    def combine(raw):
        if width == 0:
            results.append(_reduce(raw, *routes, False))
        else:
            result = _reduce_fake(raw, *routes, False)
            assert raw.data_ptr() % 32 == result.data_ptr() % 32 == 0
            reducer(n // 4, n // 32, width, threads)(
                raw, ids, inv, weights, raw, result, weights
            )
            results.append(result)

    def dx():
        combine(project())

    if mode in ("x", "w"):
        _launch_paired(dx, dw, (*w, out), out.device, caller_first=mode == "x")
    elif mode in ("row", "weight"):
        raw = project()
        _launch_paired(
            lambda: combine(raw), dw, (*w, out), out.device, caller_first=mode == "row"
        )
    elif mode == "mid":
        raw = project()
        dw()
        combine(raw)
    else:
        if mode == "first":
            dw()
        dx()
        if mode == "last":
            dw()
    return [*results, out]


@joined.register_fake
def fake_joined(x, w, routes, variant):
    return fake(x, w, None, routes, variant)


def emit(graph, target, args, olds):
    op = graph.call_function(target, args)
    op.meta["val"] = [n.meta["val"] for n in olds]
    for i, n in enumerate(olds):
        new = graph.call_function(operator.getitem, (op, i))
        new.meta["val"] = n.meta["val"]
        n.replace_all_uses_with(new)


def rewrite(graph, variant):
    ns = torch.ops.rtx_study
    ops = torch.ops.rtx_experimental
    (partner,) = [
        n for n in graph.nodes if n.target == ns.partner_seed.default and n.args[5]
    ]
    ps = graph.find_nodes(op="call_function", target=ops.situ_product.default)
    (dx,) = [n for n in ps if n.args[6] == "row_restore"]
    (dw,) = [
        n for n in ps if n.args[6] == "plain" and n.args[0].meta["val"].shape[0] == 8192
    ]
    (slot,) = dx.users
    (out,) = dw.users
    (reduce,) = slot.users
    assert reduce.target == ops.situ_reduce.default and reduce.args[-1] is False
    assert all(
        not n.kwargs and not n.args[5] and n.args[7:] == (16, True, 32, 16)
        for n in (dx, dw)
    )
    if variant.startswith("joint:"):
        with graph.inserting_before(reduce):
            emit(
                graph,
                ns.e32_joined.default,
                (
                    list(dx.args[:5]),
                    list(dw.args[:5]),
                    list(reduce.args[1:4]),
                    variant.removeprefix("joint:"),
                ),
                [reduce, out],
            )
        for n in (reduce, slot, out, dx, dw):
            graph.erase_node(n)
        stable_topological_sort(graph)
        graph.lint()
        return
    c = sorted(partner.users, key=lambda v: v.args[1])
    assert len(c) == 6 and all(
        t.target == operator.getitem and t.args[1] == i for i, t in enumerate(c)
    )
    assert (dw.args[1], dw.args[3], dw.args[2], dw.args[4], dx.args[2]) == tuple(c[:5])
    w, x, i, start, other, gate, _tile, e = partner.args
    assert w[6] is x[2] and gate and e == 32
    with graph.inserting_before(partner):
        emit(
            graph,
            ns.e32_round.default,
            (x[0], x[1], w[4], w[5], w[6], w[2], x[3], i, start, other),
            c[2:],
        )
    with graph.inserting_before(reduce):
        emit(
            graph,
            ns.e32_fork.default,
            (
                list(dx.args[:5]),
                [dw.args[j] for j in (0, 2, 4)],
                list(w[:4]),
                list(reduce.args[1:4]),
                variant,
            ),
            [reduce, out],
        )
    for n in (reduce, slot, out, dx, dw, *c, partner):
        graph.erase_node(n)
    stable_topological_sort(graph)
    graph.lint()


class Routing(screen.Routing):
    def __call__(self, graph):
        before = self.hits
        with patch.object(
            situ_backward_order, "preserve_node_ordering", lambda *args: None
        ):
            super().__call__(graph)
        if self.hits != before:
            rewrite(graph, self.opts[-1].removeprefix("fork:"))
            self.counts["tail"] += 1
