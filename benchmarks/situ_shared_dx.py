"""Benchmark-only post-grad fusion of the BF16 routed and shared input gradients."""

import operator

import torch
from torch import Tensor
from torch.fx import Node

from rtx.experimental_situ_moe import _project_panels

from .situ_partner_rng import TrainingSeeds


@torch.library.custom_op("rtx_study::shared_dx", mutates_args=(), device_types="cuda")
def shared_dx(args: list[Tensor], dense: Tensor, vector: int, lanes: int) -> Tensor:
    if len(args) != 8:
        raise ValueError("Expected the eight routed dX inputs")
    return _project_panels(
        *args, 128, True, False, False, shared_dx=dense, vector=vector, lanes=lanes
    )


@shared_dx.register_fake
def _fake(args, dense, vector, lanes):
    return torch.empty_like(dense)


def operand(n):
    if not isinstance(n, Node) or n.op != "call_function":
        return False
    v = n.meta.get("val")
    return (
        isinstance(v, Tensor)
        and v.dtype == torch.bfloat16
        and v.ndim == 2
        and all(type(s) is int for s in v.shape)
        and v.shape == (32768, 768)
        and v.is_contiguous()
        and v.storage_offset() == 0
    )


def identify(add):
    if (
        add.target != torch.ops.aten.add.Tensor
        or add.kwargs
        or len(add.args) != 2
        or not operand(add)
    ):
        return
    dense, panel = add.args
    if not operand(dense) or not operand(panel):
        return
    if (
        panel.target != torch.ops.rtx_experimental.situ_panel_project.default
        or len(panel.users) != 1
        or tuple(panel.args[8:]) != (128, True, False)
        or panel.kwargs.get("wide_down", False)
        or set(panel.kwargs) - {"wide_down"}
    ):
        return
    if dense.target != operator.getitem or dense.args[1] != 0:
        return
    op = dense.args[0]
    if (
        op.target != torch.ops.rtx_experimental.situ_product.default
        or op.args[6] != "row_restore"
    ):
        return
    return dense, panel


class Fused(TrainingSeeds):
    def __init__(self, roles, vector=4, lanes=32):
        super().__init__(roles)
        self.vector = vector
        self.lanes = lanes

    def __call__(self, graph):
        super().__call__(graph)
        for node in list(graph.nodes):
            hit = identify(node)
            if hit is None:
                continue
            dense, panel = hit
            node.target = torch.ops.rtx_study.shared_dx.default
            node.args = (list(panel.args[:8]), dense, self.vector, self.lanes)
            node.meta["eager_input_vals"] = (
                torch.fx.map_arg(node.args, lambda n: n.meta["val"]),
                {},
            )
            graph.erase_node(panel)
            self.counts["shared_dx"] += 1
