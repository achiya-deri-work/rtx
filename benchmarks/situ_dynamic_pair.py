"""Overlap gate dW with the dynamic per-row dX and its reduction for E32."""

import operator

import torch

from rtx.experimental_ms_eden import _launch_paired
from rtx.experimental_situ_eden import _product, _product_fake
from rtx.experimental_situ_moe import _reduce, _reduce_fake

from .situ_axis_pairs import weight_op
from .situ_partner_rng import TrainingSeeds


@torch.library.custom_op(
    "rtx_study::dynamic_gate_pair", mutates_args=(), device_types="cuda"
)
def paired(
    x: list[torch.Tensor],
    w: list[torch.Tensor],
    routes: list[torch.Tensor],
    first: bool,
) -> list[torch.Tensor]:
    if (len(x), len(w), len(routes)) != (5, 5, 3):
        raise ValueError("Expected both products plus the route metadata")
    out = x[0].new_empty((w[0].shape[0], w[1].shape[0] // 32), dtype=torch.bfloat16)
    dw = weight_op(w, out)
    results = []

    def dx():
        value = _product(*x, [], "row_restore", 16, True, 32, 16)[0]
        results.append(_reduce(value, *routes, False))

    _launch_paired(dx, dw, (*w, out), x[0].device, caller_first=first)
    return [*results, out]


@paired.register_fake
def fake(x, w, routes, first):
    value = _product_fake(*x, [], "row_restore", 16, True, 32, 16)[0]
    return [
        _reduce_fake(value, *routes, False),
        _product_fake(*w, [], "plain", 16, True, 32, 16)[0],
    ]


class PairSeeds(TrainingSeeds):
    """One known E32 layer only. Reject any change to the compiled pattern."""

    target = torch.ops.rtx_study.dynamic_gate_pair.default

    def __init__(self, first):
        super().__init__(("routed",), share_gradient=False)
        self.first = first
        self.hits = 0

    def __call__(self, graph):
        super().__call__(graph)
        ns = torch.ops.rtx_experimental
        products = [n for n in graph.nodes if n.target == ns.situ_product.default]
        dx = [n for n in products if n.args[6] == "row_restore"]
        if not dx:
            return
        assert len(dx) == 1
        dx = dx[0]
        (dw,) = [
            n
            for n in products
            if n.args[6] == "plain" and n.args[0].meta["val"].size(0) == 8192
        ]
        assert all(
            not n.kwargs and not n.args[5] and n.args[7:] == (16, True, 32, 16)
            for n in (dx, dw)
        ), (dx.args, dw.args)
        (x,) = dx.users
        (w,) = dw.users
        assert all(n.target == operator.getitem and n.args[1] == 0 for n in (x, w))
        (reduce,) = x.users
        assert reduce.target == ns.situ_reduce.default and reduce.args[-1] is False
        args = (
            list(dx.args[:5]),
            list(dw.args[:5]),
            list(reduce.args[1:4]),
            self.first,
        )
        nodes = list(graph.nodes)
        last = max((dx, dw, reduce), key=nodes.index)
        with graph.inserting_before(last):
            joint = graph.call_function(self.target, args)
            joint.meta["val"] = [reduce.meta["val"], w.meta["val"]]
            for j, old in enumerate((reduce, w)):
                g = graph.call_function(operator.getitem, (joint, j))
                g.meta["val"] = old.meta["val"]
                old.replace_all_uses_with(g)
        for old in (reduce, x, w, dx, dw):
            graph.erase_node(old)
        from torch._inductor.pattern_matcher import stable_topological_sort

        stable_topological_sort(graph)
        graph.lint()
        self.hits += 1
