"""Opt-in scale rounding including the two-choice direct projection."""

import torch

from . import _eden_dx_fit as fit
from . import experimental_dense_inductor as dense


class ProjectionScaleRounding(dense.DenseScaleRounding):
    """Extend dense rounding to static two-choice gradients on Torch 2.15."""

    def uuid(self):
        return dense.get_hash_for_files(
            (__file__, dense.__file__, fit.__file__),
            extra=str((torch.__version__, self.situ, self.projections)),
        )

    def __call__(self, graph):
        super().__call__(graph)
        if not self.projections or torch.__version__.split(".")[:2] != ["2", "15"]:
            return
        for rand in list(graph.nodes):
            if rand.target != dense.prims.random:
                continue
            try:
                view = dense._single(rand)
                dense._require(
                    view.target == torch.ops.aten.slice.Tensor
                    and not view.kwargs
                    and view.args[1:]
                    in ((0, 256), (0, 256, 2**63 - 1), (0, 256, 2**63 - 1, 1))
                )
                node = dense._single(view)
                dense._require(
                    node.target == fit._axes._opoverload
                    and not node.kwargs
                    and len(node.args) in (4, 5)
                    and node.args[4:] in ((), (-1,))
                )
                y, draws, sources, qk = node.args[:4]
                dense._require(
                    draws is view and len(sources) in (0, 2) and type(qk) is bool
                )
                seeds, index, length = dense._seed(rand)
                v = y.meta.get("val")
                dense._require(isinstance(v, torch.Tensor) and v.ndim == 2)
                dense._tensor(y, torch.bfloat16, tuple(v.shape))
                m, n = v.shape
                dense._require(
                    m % 128 == n % 128 == 0
                    and 0 < m * n < 2**31
                    and length == 256 + m * n // 8
                )
                dense._replace(node, fit._axes, (y, seeds, sources, qk, index))
                for old in (view, rand, rand.args[1]):
                    graph.erase_node(old)
                self.counts["projections"] += 1
                self.counts["bytes"] += length * 4
            except dense._Skip:
                continue
        graph.lint()
