"""E32 multi-bank Inductor study. Match producers by FX edges, preserving per-layer RNG."""

import operator
from collections import Counter

import torch
from torch._inductor.pattern_matcher import stable_topological_sort

from . import situ_e32_overlap, situ_e32_tail, situ_floor_restore
from .situ_partner_rng import TrainingSeeds


def items(op, count):
    values = sorted(op.users, key=lambda n: n.args[1])
    assert len(values) == count
    assert all(
        n.target == operator.getitem and n.args == (op, i) for i, n in enumerate(values)
    )
    return values


def product(node):
    (op,) = node.users
    assert (
        op.target == torch.ops.rtx_experimental.situ_product.default and not op.kwargs
    )
    return op


def pair_hidden(graph, bank):
    # The paired partner provides the weight and hidden gradient scales.
    sc = items(bank, 6)
    dw, hidden = product(sc[0]), product(sc[4])
    assert dw.args[6:] == ("plain", 16, True, 32) and not dw.args[5]
    assert tuple(dw.args[1:5]) == (sc[0], sc[2], sc[1], sc[3])
    assert hidden.args[6] in ("adjoint_paired_stream", "adjoint_paired_fma")
    assert hidden.args[7:] == (16, False, 32, 16, True)
    assert hidden.args[2] is sc[4] and hidden.args[4] is sc[5]
    outs = items(dw, 1) + items(hidden, 5)
    with graph.inserting_before(hidden):
        situ_e32_tail.emit(
            graph,
            situ_e32_overlap.down_pair._opoverload,
            (
                list(dw.args[:5]),
                [*hidden.args[:5], *hidden.args[5]],
                hidden.args[6],
                True,
            ),
            outs,
        )
    for old in [*outs, hidden, dw]:
        graph.erase_node(old)


def pair_gate(graph, bank, layout):
    # Shared experts have their own row_restore. Only consume the products
    # that take the gate bank's two layouts and its scale vector.
    sc = items(bank, 6)
    dw, dx = product(sc[0]), product(sc[4])
    assert all(not n.args[5] and n.args[7:] == (16, True, 32, 16) for n in (dx, dw))
    assert dw.args[6] == "plain" and dx.args[6] == "row_restore"
    assert tuple(dw.args[1:5]) == (sc[0], sc[2], sc[1], sc[3])
    assert dx.args[2] is sc[4]
    (slot,) = items(dx, 1)
    (out,) = items(dw, 1)
    (reduce,) = slot.users
    assert (
        reduce.target == torch.ops.rtx_experimental.situ_reduce.default
        and reduce.args[4] is False
    )
    div = dx.args[4]
    mul, r = div.args
    lo, hi = mul.args
    assert (
        div.target == torch.ops.aten.div.Tensor
        and mul.target == torch.ops.aten.mul.Tensor
    )
    assert lo.target == hi.target == torch.ops.aten.select.int
    assert lo.args == (sc[5], 0, 0) and hi.args == (sc[5], 0, 1)
    assert len(sc[5].users) == 2 and all(len(n.users) == 1 for n in (div, mul, lo, hi))
    w, x, index, start, other, gate, tile, e = bank.args
    assert gate and e == 32 and tile in ("64x32x128", "64x64x256") and w[6] is x[2]
    with graph.inserting_before(bank):
        restore = graph.call_function(
            situ_floor_restore.restore._opoverload,
            (w, x, index, start, other, r, layout),
        )
        restore.meta["val"] = [*bank.meta["val"][:5], div.meta["val"]]
    bank.replace_all_uses_with(restore)
    sc[5].meta["val"] = div.meta["val"]
    div.replace_all_uses_with(sc[5])
    with graph.inserting_before(reduce):
        situ_e32_tail.emit(
            graph,
            torch.ops.rtx_study.e32_joined.default,
            (list(dx.args[:5]), list(dw.args[:5]), list(reduce.args[1:4]), "x_0_128"),
            [reduce, out],
        )
    for old in (reduce, slot, out, dx, dw, div, mul, lo, hi, bank):
        graph.erase_node(old)


class DecoderPass(TrainingSeeds):
    def __init__(self, depth, capacity):
        super().__init__(("routed",), share_gradient=False)
        self.depth = depth
        self.capacity = capacity

    def __call__(self, graph):
        super().__call__(graph)
        banks = [
            n
            for n in graph.nodes
            if n.target == torch.ops.rtx_study.partner_seed.default and n.args[-1] == 32
        ]
        if not banks:
            return
        # Original Inductor seed array and index remain live. No separate
        # generator reservation can disturb projection or shared expert draws.
        sites = Counter((n.args[0][6], n.args[2], n.args[5]) for n in banks)
        assert len(sites) == 2 * self.depth == len(banks)
        for bank in banks:
            seed = bank.args[0][6]
            assert seed is bank.args[1][2]
            assert sites[seed, bank.args[2], not bank.args[5]] == 1
            if bank.args[5]:
                pair_gate(graph, bank, "v_1" if self.capacity == 1024 else "n_1")
                self.counts["gate"] += 1
            else:
                pair_hidden(graph, bank)
                self.counts["down"] += 1
        stable_topological_sort(graph)
        graph.lint()
