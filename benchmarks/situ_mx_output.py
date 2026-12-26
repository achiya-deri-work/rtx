"""Expose saved MXFP8 SiTU slots to the same E128 or E32 reduction as NVFP4."""

import torch
from torch import Tensor
from torch.fx import Node

from rtx._moe_execution import allocate, execute, layout
from rtx.experimental_situ_moe import _reduce
from rtx.moe import _config_key, _validate

from .situ_share_dy import _cast_input
from .situ_shared_dx import operand
from .situ_shared_output import SharedOutput


def _check(source, ids, inverse, weights, dense=None, residual=None):
    specs = [
        (source, (131072, 768), torch.bfloat16),
        (ids, (128, 1024), torch.int64),
        (inverse, (32768, 4), torch.int64),
        (weights, (128, 1024), torch.float32),
    ]
    if dense is not None:
        specs.append((dense, (32768, 768), torch.bfloat16))
    if residual is not None:
        specs.append((residual, (64, 512, 768), torch.bfloat16))
    for t, shape, dtype in specs:
        if (
            t.shape != shape
            or t.dtype != dtype
            or t.device != source.device
            or not t.is_contiguous()
            or t.data_ptr() % 16
        ):
            raise ValueError(
                f"Expected an aligned {shape} {dtype} tensor, got {t.shape} {t.stride()} {t.dtype}"
            )


@torch.library.custom_op(
    "rtx_study::mx_slot_reduce", mutates_args=(), device_types="cuda"
)
def reduce_slots(
    source: Tensor, ids: Tensor, inverse: Tensor, weights: Tensor, combine: bool
) -> Tensor:
    from rtx.kernels.mxfp8_moe_token_reduce import compile_token_reduce

    _check(source, ids, inverse, weights)
    y = _fake_reduce(source, ids, inverse, weights, combine)
    op = compile_token_reduce(
        32768, 768, 128, 1024, 4, 128, "combine" if combine else "dx", 1024
    )
    op(source, ids, inverse, weights, source, y, weights)
    return y


@reduce_slots.register_fake
def _fake_reduce(source, ids, inverse, weights, combine):
    return source.new_empty(
        (inverse.shape[0], source.shape[1]),
        dtype=torch.float32 if combine else torch.bfloat16,
    )


@torch.library.custom_op("rtx_study::mx_slot_add", mutates_args=(), device_types="cuda")
def slot_add(
    source: Tensor,
    ids: Tensor,
    inverse: Tensor,
    weights: Tensor,
    dense: Tensor,
    residual: Tensor | None,
    vector: int,
    lanes: int,
) -> Tensor:
    from rtx.kernels.mxfp8_moe_token_reduce import compile_panel_reduce

    _check(source, ids, inverse, weights, dense, residual)
    combine = residual is not None
    op = compile_panel_reduce(
        32768,
        768,
        128,
        1024,
        4,
        1024,
        768,
        combine,
        vector=vector,
        lanes=lanes,
        add_shared=True,
        add_residual=combine,
    )
    out = torch.empty_like(dense)
    op(
        source,
        ids,
        inverse,
        weights,
        dense,
        out,
        residual.flatten(0, 1) if combine else weights,
    )
    return out.view_as(residual) if combine else out


@slot_add.register_fake
def _fake_add(source, ids, inverse, weights, dense, residual, vector, lanes):
    return torch.empty_like(residual if residual is not None else dense)


class SlotExperts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gu, down, ids, weights, inverse, config_key):
        shape = (
            x.shape[0],
            x.shape[1],
            gu.shape[0],
            ids.shape[1],
            inverse.shape[1],
            down.shape[2],
        )
        ctx.e32 = shape == (8192, 512, 32, 1024, 4, 128)
        if not ctx.e32 and shape != (32768, 768, 128, 1024, 4, 128):
            raise ValueError("Expected 8K E32 or 32K E128")
        key, dtypes, sizes, views, outputs = layout(
            shape, config_key, "slots_situ_product_forward"
        )
        buffers = allocate(x, dtypes, sizes, views)
        execute(
            [x, gu.flatten(0, 1), down.flatten(0, 1), ids, weights, inverse],
            buffers,
            key,
        )
        saved = [buffers[i] for i in outputs]
        ctx.save_for_backward(x, gu, down, ids, weights, inverse, *saved)
        ctx.shape, ctx.config_key = shape, config_key
        if ctx.e32:
            return _reduce(saved[-1], ids, weights, inverse, True)
        return reduce_slots(saved[-1], ids, inverse, weights, True)

    @staticmethod
    def backward(ctx, dy):
        x, gu, down, ids, weights, inverse, *saved = ctx.saved_tensors
        phase = "situ_product_backward" if ctx.e32 else "slots_situ_product_backward"
        key, dtypes, sizes, views, outputs = layout(ctx.shape, ctx.config_key, phase)
        buffers = allocate(x, dtypes, sizes, views)
        execute(
            [
                x,
                gu.flatten(0, 1),
                down.flatten(0, 1),
                ids,
                weights,
                inverse,
                dy.contiguous(),
                *saved,
            ],
            buffers,
            key,
        )
        slots, dgu, dd, dr = (buffers[i] for i in outputs)
        dx = slots if ctx.e32 else reduce_slots(slots, ids, inverse, weights, False)
        return dx, dgu.view(gu.shape), dd.view(down.shape), None, dr, None, None


def saved(x, gu, down, route, *, config):
    _validate(x, gu, down, *route)
    return SlotExperts.apply(x, gu, down, *route, _config_key(config))


def _user(node, target):
    if len(node.users) != 1:
        return None
    child = next(iter(node.users))
    if child.target == target and not child.kwargs and len(child.args) == 2:
        return child
    return None


def match(raw):
    add = _user(raw, torch.ops.aten.add.Tensor)
    if add is None:
        return
    dense = add.args[1] if add.args[0] is raw else add.args[0]
    if raw.args[-1] is False:
        if operand(add) and operand(dense) and operand(raw):
            return add, dense, None, (raw,)
        return
    if raw.args[-1] is not True or add.args[0] is not raw:
        return
    wide = dense
    dense = _cast_input(wide, torch.float32)
    if not operand(dense) or wide.kwargs or len(wide.users) != 1:
        return
    cast = _user(add, torch.ops.prims.convert_element_type.default)
    if _cast_input(cast, torch.bfloat16) is not add or not operand(cast):
        return
    view = _user(cast, torch.ops.aten.reshape.default)
    if view is None:
        return
    root = _user(view, torch.ops.aten.add.Tensor)
    if root is None or root.args[1] is not view:
        return
    residual = root.args[0]
    for n in (root, residual, view):
        if not isinstance(n, Node):
            return
        v = n.meta["val"]
        if (
            v.shape != (64, 512, 768)
            or v.dtype != torch.bfloat16
            or not v.is_contiguous()
            or v.storage_offset()
        ):
            return
    return root, dense, residual, (view, cast, add, wide, raw)


class Matched(SharedOutput):
    def __call__(self, graph):
        super().__call__(graph)
        for raw in list(graph.nodes):
            if raw.target != torch.ops.rtx_study.mx_slot_reduce.default:
                continue
            hit = match(raw)
            if hit is None:
                continue
            root, dense, residual, dead = hit
            root.target = torch.ops.rtx_study.mx_slot_add.default
            vector, lanes = (
                (self.out_vector, self.out_lanes)
                if residual is not None
                else (self.vector, self.lanes)
            )
            root.args = (*raw.args[:4], dense, residual, vector, lanes)
            root.meta["eager_input_vals"] = (
                torch.fx.map_arg(root.args, lambda n: n.meta["val"]),
                {},
            )
            for n in dead:
                graph.erase_node(n)
            self.counts["mx_output" if residual is not None else "mx_dx"] += 1
