"""Inductor owns the public result buffers. RTX selects kernels at runtime."""

import torch
from torch._inductor import ir


class _PrologueOutputs(ir.ExternKernelAlloc):
    def codegen(self, wrapper):
        from torch._inductor.virtualized import V

        # Inductor can discard any tuple element, including rstd in inference.
        live = [(name, node) for name, node in zip(self.out_arg_names, self.out_variant_output_nodes)
                if node.get_name() not in V.graph.removed_buffers]
        self.out_arg_names = tuple(name for name, _ in live)
        self.out_variant_output_nodes = [node for _, node in live]
        self.codegen_comment(wrapper)
        wrapper.generate_extern_kernel_multi_out(self)


def _forward(x, affine, sin, cos, *gain, eps, mx, policy, payload=None, scales=None, rstd=None,
             refined=False, residual=None):
    from .qk_prologue import _cuda_forward

    return _cuda_forward(x, affine, sin, cos, eps, mx, policy, gain[0] if gain else None,
                         out=(payload, scales, rstd, residual), refined=refined)


def _backward(dy, affine, sin, cos, rstd, *optional, present, mask, policy, round_dy=False, dx=None, dw=None, ds=None, dc=None):
    from .qk_prologue import _cuda_backward

    tensors = iter(optional)
    # Older compiled launchers have four optional inputs.
    x, payload, scales, gain = (next(tensors) if enabled else None for enabled in present[:4])
    residual = next(tensors, None)
    outputs = (dx, dw, ds, dc)
    mask &= sum(1 << i for i, result in enumerate(outputs) if result is not None)
    return _cuda_backward(dy, affine, sin, cos, rstd, x, payload, scales, mask, policy, gain,
                          out=outputs, round_dy=round_dy, residual=residual)


def _outputs(name, tensors, kwargs, specs):
    device = tensors[0].get_device()
    inputs = [ir.ExternKernel.realize_input(tensor) for tensor in tensors]
    node = _PrologueOutputs(ir.MultiOutputLayout(device=device), inputs, kwargs=kwargs,
                            python_kernel_name=name)
    node.out_arg_names = tuple(spec[0] for spec in specs)
    nodes = []
    for i, (_, dtype, shape) in enumerate(specs):
        layout = ir.FixedLayout(device, dtype, shape)
        nodes.append(ir.AllocatingMultiOutput(layout, node, [(tuple, i)]))
    node.outputs = node.out_variant_output_nodes = nodes
    return tuple(ir.TensorBox.create(output) for output in nodes)


def register():
    from torch._inductor.lowering import fallback_handler, lowerings, register_lowering
    from torch._inductor.virtualized import V

    ops = torch.ops.rtx
    torch._rtx_qk_prologue_forward = _forward
    torch._rtx_qk_prologue_backward = _backward
    fallback_forward = fallback_handler(ops.qk_prologue_forward.default)
    fallback_refined = fallback_handler(ops.qk_prologue_refined.default)
    fallback_backward = fallback_handler(ops.qk_prologue_backward.default)

    @register_lowering(ops.qk_prologue_forward.default, type_promotion_kind=None)
    def forward(x, affine, sin, cos, eps, mx, policy_key, log_gain=None):
        if x.get_device().type != "cuda" or V.graph.cpp_wrapper:
            return fallback_forward(x, affine, sin, cos, eps, mx, policy_key, log_gain)
        shape = x.get_size()
        tensors = [x, affine, sin, cos]
        if log_gain is not None:
            tensors.append(log_gain)
        return _outputs("torch._rtx_qk_prologue_forward", tensors,
                        dict(eps=eps, mx=mx, policy=policy_key), (
            ("payload", torch.float8_e4m3fn if mx else x.get_dtype(), shape),
            ("scales", torch.uint8, [*shape[:-1], shape[-1] // 32] if mx else [0]),
            ("rstd", torch.float32, shape[:-1]),
        ))

    @register_lowering(ops.qk_prologue_refined.default, type_promotion_kind=None)
    def refined(x, affine, sin, cos, eps, policy_key, log_gain=None):
        if x.get_device().type != "cuda" or V.graph.cpp_wrapper:
            return fallback_refined(x, affine, sin, cos, eps, policy_key, log_gain)
        shape = x.get_size()
        tensors = [x, affine, sin, cos]
        if log_gain is not None:
            tensors.append(log_gain)
        return _outputs("torch._rtx_qk_prologue_forward", tensors,
                        dict(eps=eps, mx=True, policy=policy_key, refined=True), (
            ("payload", torch.float8_e4m3fn, shape),
            ("scales", torch.uint8, [*shape[:-1], shape[-1] // 32]),
            ("rstd", torch.float32, shape[:-1]),
            ("residual", torch.uint8, [*shape[:-1], shape[-1] // 2]),
        ))

    @register_lowering(ops.qk_prologue_backward.default, type_promotion_kind=None)
    def backward(dy, affine, sin, cos, rstd, x, payload, scales, mask, policy_key, log_gain=None, round_dy=False,
                 residual=None):
        if V.graph.cpp_wrapper:
            return fallback_backward(dy, affine, sin, cos, rstd, x, payload, scales, mask, policy_key,
                                     log_gain, round_dy, residual)
        # The saved buffers use the contiguous producer ABI. Caller
        # activations, cotangents, tables, and parameters accept arbitrary strides.
        def saved(t):
            return ir.ExternKernel.require_contiguous(ir.ExternKernel.realize_input(t)) if t is not None else None

        optional = (x, saved(payload), saved(scales), log_gain, saved(residual))
        tensors = [dy, affine, sin, cos, saved(rstd), *(t for t in optional if t is not None)]
        specs = [(name, torch.bfloat16 if round_dy and i == 0 else t.get_dtype(), t.get_size()) if mask & (1 << i)
                 else (name, dy.get_dtype(), [0])
                 for i, (name, t) in enumerate(zip(("dx", "dw", "ds", "dc"), tensors[:4]))]
        return _outputs("torch._rtx_qk_prologue_backward", tensors,
                        dict(present=tuple(t is not None for t in optional), mask=mask, policy=policy_key,
                             round_dy=round_dy), specs)

    @register_lowering(ops.qk_prologue_gain_backward.default, type_promotion_kind=None)
    def gain_backward(grad, weight, log_gain, need_weight, need_gain):
        aten = torch.ops.aten
        gain = lowerings[aten.exp.default](log_gain)
        effective_gain = lowerings[aten.unsqueeze.default](gain, -1)
        mul = lowerings[aten.mul.Tensor]

        def empty():
            return lowerings[aten.empty.memory_format]([0], dtype=grad.get_dtype(), device=grad.get_device())

        dw = mul(grad, effective_gain) if need_weight else empty()
        dg = lowerings[aten.sum.dim_IntList](mul(grad, mul(weight, effective_gain)), [-1]) if need_gain else empty()
        return dw, dg
