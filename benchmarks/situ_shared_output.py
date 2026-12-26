"""Fold a single-use shared SiTU add into the routed forward reduction."""

import torch
from torch import Tensor
from torch.fx import Node

from rtx.experimental_situ_moe import _project_panels

from .situ_share_dy import _cast_input
from .situ_shared_dx import Fused, operand


@torch.library.custom_op(
    "rtx_study::shared_output", mutates_args=(), device_types="cuda"
)
def shared_output(
    args: list[Tensor], dense: Tensor, residual: Tensor, vector: int, lanes: int
) -> Tensor:
    if len(args) != 8:
        raise ValueError("Expected eight routed forward operands")
    return _project_panels(
        *args,
        128,
        False,
        True,
        True,
        shared_output=dense,
        residual=residual.flatten(0, 1),
        vector=vector,
        lanes=lanes,
    ).view_as(residual)


@shared_output.register_fake
def _fake(args, dense, residual, vector, lanes):
    return torch.empty_like(residual)


def identify(node):
    add = _cast_input(node, torch.bfloat16)
    if (
        add is None
        or node.kwargs
        or not operand(node)
        or add.target != torch.ops.aten.add.Tensor
        or len(add.args) != 2
        or add.kwargs
        or len(add.users) != 1
    ):
        return
    panel, wide = add.args
    dense = _cast_input(wide, torch.float32)
    if (
        dense is None
        or not operand(dense)
        or wide.kwargs
        or len(wide.users) != 1
        or not isinstance(panel, Node)
        or panel.target != torch.ops.rtx_experimental.situ_panel_project.default
        or panel.kwargs
        or len(panel.users) != 1
        or tuple(panel.args[8:]) != (128, False, True, True)
    ):
        return
    output = node.meta["val"]
    for part in (panel, wide, add):
        value = part.meta.get("val")
        if (
            not isinstance(value, Tensor)
            or value.dtype != torch.float32
            or value.shape != output.shape
            or value.device != output.device
        ):
            return
    if dense.meta["val"].device != output.device:
        return
    return panel, dense, wide, add


def residual_match(node):
    # The Torch 2.15 Inductor decoder promotes the intermediate cast through
    # the residual addition. This is a study of that particular lowering.
    if node.target != torch.ops.aten.add.Tensor or node.kwargs or len(node.args) != 2:
        return
    residual, view = node.args
    if (
        not isinstance(residual, Node)
        or not isinstance(view, Node)
        or view.target != torch.ops.aten.reshape.default
        or len(view.users) != 1
    ):
        return
    for part in (residual, view, node):
        v = part.meta.get("val")
        if (
            not isinstance(v, Tensor)
            or v.dtype != torch.bfloat16
            or v.shape != (64, 512, 768)
            or not v.is_contiguous()
            or v.storage_offset() != 0
        ):
            return
    cast = view.args[0]
    if not isinstance(cast, Node) or len(cast.users) != 1:
        return
    found = identify(cast)
    if found is not None:
        return residual, view, cast, *found


class SharedOutput(Fused):
    def __init__(self, roles, vector=4, lanes=32):
        super().__init__(roles)
        self.out_vector = vector
        self.out_lanes = lanes

    def __call__(self, graph):
        super().__call__(graph)
        for node in list(graph.nodes):
            hit = residual_match(node)
            if hit is None:
                continue
            residual, view, cast, panel, dense, wide, add = hit
            node.target = torch.ops.rtx_study.shared_output.default
            node.args = (
                list(panel.args[:8]),
                dense,
                residual,
                self.out_vector,
                self.out_lanes,
            )
            node.meta["eager_input_vals"] = (
                torch.fx.map_arg(node.args, lambda n: n.meta["val"]),
                {},
            )
            for dead in (view, cast, add, wide, panel):
                graph.erase_node(dead)
            self.counts["shared_output"] += 1
