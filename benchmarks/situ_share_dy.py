"""Opt-in Inductor experiment for the paired SiTU training benchmark."""

from collections import Counter
from contextlib import contextmanager

import torch
from torch.fx import Node

# These arguments only read the combined expert output gradient.
_READERS = {
    "rtx_experimental.situ_dual_peaks.default": 0,
    "rtx_experimental.situ_scatter_dy.default": 0,
    "rtx_experimental.situ_token_dw.default": 0,
    "rtx_experimental.mx_glu_adjoint.default": 3,
}


def _cast_input(node, dtype):
    if (
        isinstance(node, Node)
        and node.op == "call_function"
        and node.target is torch.ops.prims.convert_element_type.default
        and len(node.args) == 2
        and node.args[1] == dtype
        and isinstance(node.args[0], Node)
    ):
        return node.args[0]


def _same_layout(source, cast):
    x = source.meta.get("val")
    y = cast.meta.get("val")
    return (
        isinstance(x, torch.Tensor)
        and isinstance(y, torch.Tensor)
        and x.dtype == y.dtype == torch.bfloat16
        and x.ndim == 2
        and x.device == y.device
        and all(type(n) is int for n in (*x.shape, *y.shape))
        and x.shape == y.shape
        and x.is_contiguous()
        and x.stride() == y.stride()
        and x.storage_offset() == 0
    )


class ShareGradient:
    def __init__(self):
        self.counts = Counter()

    def __call__(self, graph):
        for reader in list(graph.nodes):
            name = str(reader.target)
            index = _READERS.get(name)
            if (
                reader.op != "call_function"
                or index is None
                or len(reader.args) <= index
            ):
                continue
            cast = reader.args[index]
            up = _cast_input(cast, torch.bfloat16)
            source = _cast_input(up, torch.float32)
            if source is None or not _same_layout(source, cast):
                continue
            reader.update_arg(index, source)
            self.counts[name] += 1
            if not cast.users:
                graph.erase_node(cast)
                if not up.users:
                    graph.erase_node(up)


@contextmanager
def share_gradient():
    from torch._inductor import config

    if config.post_grad_custom_pre_pass is not None:
        raise RuntimeError("This experiment requires an unused post-grad pass")
    rewrite = ShareGradient()
    with config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False):
        yield rewrite.counts
    if set(rewrite.counts) != set(_READERS):
        raise RuntimeError(
            f"Incomplete gradient sharing in paired run {rewrite.counts}"
        )
