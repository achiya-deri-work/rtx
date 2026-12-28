"""Study the packed Edu residual after AOTAutograd has placed the random draws.

Torch 2.15 Inductor promotes the BF16 cast between these two adds. The
corresponding eager operator rounds twice, so this is an opt-in experiment
only for the compiled training objective with that lowering.
"""

import torch
from torch import Tensor
from torch.fx import Node

from rtx.experimental_situ_panel import _half_panel

from .situ_share_dy import _cast_input


def capture_combined(model, opt, tables, data, log):
    from torch._inductor import config

    from . import train_packed_text as text

    if not torch.__version__.startswith("2.15.") or config.emulate_precision_casts:
        raise ValueError("Expected Torch 2.15 with default FP32 add promotion")
    if config.post_grad_custom_pre_pass is not None:
        raise ValueError("Another Inductor post-grad pass is already active")
    rewrite = PackedCombine()
    with config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False):
        result = text.prepare_training(model, opt, tables, data, log)
    if rewrite.count != len(model.layers) - 1:
        raise RuntimeError(
            f"Fused {rewrite.count} internal blocks, expected {len(model.layers) - 1}. "
            "Check half-panel tuning choices and the compiled graph."
        )
    return result


@torch.library.custom_op("rtx_study::packed_half_residual", mutates_args=(), device_types="cuda")
def _residual(args: list[Tensor], shared: Tensor, residual: Tensor) -> Tensor:
    if len(args) != 8:
        raise ValueError("Expected eight routed panel operands")
    return _half_panel(
        *args, 128, False, True, False, shared=shared, residual=residual
    )


@_residual.register_fake
def _fake(args, shared, residual):
    return torch.empty_like(residual)


def _add(node):
    return (
        isinstance(node, Node) and node.target == torch.ops.aten.add.Tensor
        and len(node.args) == 2 and not node.kwargs
    )


def _token(node, dtype):
    t = node.meta.get("val") if isinstance(node, Node) else None
    return (
        isinstance(t, Tensor) and t.dtype == dtype and t.is_cuda
        and t.shape == (51200, 1024) and t.is_contiguous() and t.storage_offset() == 0
    )


class PackedCombine:
    def __init__(self):
        self.count = 0

    def __call__(self, graph):
        for node in list(graph.nodes):
            # The next attention producer requires a materialized BF16
            # residual. The final sparse head indexes in FP32 before its
            # RMSNorm, so forcing that boundary there changes the loss.
            if not _add(node) or not any(
                user.target == torch.ops.rtx.optim_prenorm_pack.default
                and user.args[0] is node for user in node.users
            ):
                continue
            residual, cast = node.args
            add = _cast_input(cast, torch.bfloat16)
            if not _add(add):
                continue
            panel, wide = add.args
            shared = _cast_input(wide, torch.float32)
            if (
                shared is None
                or not isinstance(panel, Node)
                or panel.target != torch.ops.rtx_experimental.situ_half_panel.default
                or tuple(panel.args[8:]) != (128, False, True)
                or panel.kwargs.get("wide_down", False)
                or set(panel.kwargs) - {"wide_down"}
                or any(len(t.users) != 1 for t in (cast, add, panel, wide))
                or not all(_token(t, torch.bfloat16) for t in (shared, residual, cast, node))
                or not all(_token(t, torch.float32) for t in (panel, wide, add))
            ):
                continue
            node.target = torch.ops.rtx_study.packed_half_residual.default
            node.args = (list(panel.args[:8]), shared, residual)
            node.meta["eager_input_vals"] = (
                torch.fx.map_arg(node.args, lambda n: n.meta["val"]), {},
            )
            for dead in (cast, add, panel, wide):
                graph.erase_node(dead)
            self.count += 1
