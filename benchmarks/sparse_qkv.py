"""Private 303M study for the inverse RoPE to QKV projection boundary."""

import torch
from torch import Tensor
from torch.library import custom_op

from rtx import _mxfp8_cute as mx
from rtx._qk_mxfp8_projected import _backward_output, _project_output
from rtx.fp8 import _intern_prequant_config, _mxfp8_linear_prequant_op
from rtx.fp8_bwd import _bwd_runner_for_shape, _intern_bwd_config
from rtx.kernels.mxfp8 import MXFP8Problem
from rtx.kernels.mxfp8_inverse_pack import InverseQKVPack
from rtx.kernels.mxfp8_vector_quad import GateTransposes, launch
from rtx.kernels.qk_mxfp8_projection import dgrad_zero_dq


def enable(model):
    """Use only the sparse study's fixed vector-quad schedules and frozen affine."""
    for block in model.blocks:
        if block.qkv_mode != "vector" or not block.mx_attention:
            raise ValueError(
                "Inverse packing needs vector MXFP8 QKV and MXFP8 attention"
            )
        cfg = block.qkv_options
        block.inverse_pack = (
            _intern_prequant_config(cfg["dynamic_config"]),
            _intern_bwd_config(cfg["backward_config"]),
        )


@custom_op(
    "rtx_study::sparse_qkv_backward", mutates_args={"scratch"}, device_types="cuda"
)
def _backward(
    x: Tensor,
    weight: Tensor,
    y: Tensor,
    ys: Tensor,
    delta: Tensor,
    scratch: Tensor,
    cu: Tensor,
    saved: list[Tensor],
    tables: list[Tensor],
    schedule: list[int],
    key: str,
) -> tuple[Tensor, Tensor]:
    state = [None, *saved]
    plan = mx._check_backward(
        scratch, cu, state, tables, 512, 0, schedule, prepared=True
    )
    t = x.size(0)
    if (
        t not in (15360, 30720)
        or x.shape != (t, 768)
        or weight.shape != (2304, 768)
        or scratch.shape != (t, 12, 64)
        or state[5].shape != scratch.shape
        or len(tables) != 4
        or cu.numel() != 1 + t // 512
        or y.shape != scratch.shape
        or ys.shape != state[4].shape
        or y.dtype != torch.uint8
        or ys.dtype != torch.uint8
        or delta.shape != state[1].shape
        or delta.dtype != torch.float32
        or any(
            z.device != scratch.device or not z.is_contiguous()
            for z in (x, weight, y, ys, delta, scratch)
        )
        or any(z.dtype != torch.bfloat16 or z.data_ptr() % 8 for z in (x, weight))
    ):
        raise ValueError("Expected contiguous D768 MHA64 study operands")
    with torch.cuda.device(x.device):
        dq, dkv, _ = mx._grad(
            None,
            cu,
            state,
            512,
            0,
            False,
            plan,
            prepared=(y, ys, delta, scratch),
            combined=True,
        )
        runner = _bwd_runner_for_shape(MXFP8Problem(t, 2304, 768), key, x.device)
        if runner.stream_schedule != "dual_stream" or runner.quad_quant is None:
            raise ValueError("Expected a dual-stream vector quad runner")
        dx, dw = runner.dx, runner.dw
        q, qs, k, ks = state[3:7]
        launch(
            InverseQKVPack(sequence_panel=True),
            t,
            64,
            dq,
            dkv,
            *tables,
            q,
            qs,
            state[-2],
            k,
            ks,
            state[-1],
            dx.quantized_a,
            dx.scales_a,
            dw.quantized_a,
            dw.scales_a,
        )
        launch(
            GateTransposes(t, 2304, 768),
            t,
            2304,
            x,
            weight,
            dw.quantized_b,
            dx.quantized_b,
            dw.scales_b,
            dx.scales_b,
        )
        grad_x, grad_w = torch.empty_like(x), torch.empty_like(weight)
        caller = torch.cuda.current_stream(x.device)
        runner.dx_stream.wait_stream(caller)
        runner.dw_stream.wait_stream(caller)
        try:
            with torch.cuda.stream(runner.dx_stream):
                dx.matmul(grad_x)
            with torch.cuda.stream(runner.dw_stream):
                dw.matmul(grad_w)
        finally:
            caller.wait_stream(runner.dx_stream)
            caller.wait_stream(runner.dw_stream)
        return grad_x, grad_w


@_backward.register_fake
def _fake(x, weight, *args):
    return torch.empty_like(x), torch.empty_like(weight)


class _Joint(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x, weight, out_weight, affine, gain, sin, cos, cu, skip, fwd_key, bwd_key
    ):
        if any(t.requires_grad for t in (affine, gain, sin, cos)):
            raise ValueError("Only frozen Q/K affine, gain and RoPE are supported")
        qkv = _mxfp8_linear_prequant_op(x, weight, fwd_key)
        q, k, v = qkv.view(x.size(0), 36, 64).chunk(3, 1)
        tables = [affine, gain, sin, cos]
        plan = mx.native_plan(
            64, hq=12, hk=12, bound=512, batch=cu.numel() - 1
        )._replace(inverse=2)
        ctx.schedule = list(plan)
        ctx.key = bwd_key
        state = mx._forward(
            q, k, v, cu, 512, 0, False, tables, 1e-5, ctx.schedule, None, 0, True
        )
        scales = state.pop(3)
        ctx.save_for_backward(x, weight, out_weight, cu, scales, *tables, *state)
        return _project_output(state[0], out_weight, skip, scales)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, weight, out_weight, cu, scales, *saved = ctx.saved_tensors
        tables, state = saved[:4], saved[4:]
        dy = dy.contiguous()
        out, _, _ = _backward_output(state[0], (scales,), True)
        dweight = torch.mm(dy.T, out.flatten(1), out_dtype=torch.float32).bfloat16()
        y, ys, delta, scratch = dgrad_zero_dq(
            dy, out_weight, out, cu, 512, head_major=True, out_scales=None
        )
        dx, dw = _backward(
            x,
            weight,
            y.view(torch.uint8),
            ys,
            delta,
            scratch,
            cu,
            state[1:],
            tables,
            ctx.schedule,
            ctx.key,
        )
        return (
            dx,
            dw,
            dweight,
            None,
            None,
            None,
            None,
            None,
            dy if ctx.needs_input_grad[8] else None,
            None,
            None,
        )


@torch.compiler.allow_in_graph
def joint(*args):
    return _Joint.apply(*args)
