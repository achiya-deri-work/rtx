"""Force a specific tail order on the isolated H128 routed backward graph."""

import torch
from torch._inductor.fx_passes.control_dependencies import preserve_node_ordering
from torch._inductor.pattern_matcher import stable_topological_sort
from torch.utils._ordered_set import OrderedSet

from .situ_partner_rng import TrainingSeeds


class InputFirst(TrainingSeeds):
    def __call__(self, graph):
        super().__call__(graph)
        ops = torch.ops.rtx_experimental
        reductions = [
            n
            for n in graph.find_nodes(
                op="call_function", target=ops.situ_reduce.default
            )
            if n.args[4] is False
        ]
        if not reductions:
            return
        (reduce,) = reductions
        products = graph.find_nodes(op="call_function", target=ops.situ_product.default)
        (dx,) = [p for p in products if p.args[6] == "row_restore"]
        experts = dx.args[9]
        tokens, width = reduce.meta["val"].shape
        assert (experts, tokens, width) in (
            (128, 8192, 768),
            (64, 4096, 1024),
            (32, 4096, 512),
            (32, 8192, 512),
        )
        (dw,) = [
            p
            for p in products
            if p.args[6] == "plain"
            and tuple(p.meta["val"][0].shape) == (experts * 256, width)
        ]
        assert reduce.args[0].args[0] is dx
        assert dw.args[9] == experts
        preserve_node_ordering(graph, {dw: OrderedSet([reduce])})
        stable_topological_sort(graph)
        graph.lint()
        self.counts["input_first"] += 1
