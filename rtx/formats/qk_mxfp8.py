"""Differentiable row-major MXFP8 tensor transport for the QK prologue."""

from __future__ import annotations

import torch
from torchao.quantization.quantize_.common.kernel_preference import KernelPreference

from .mxfp8 import MXTensor


class QKMXFP8Tensor(MXTensor):
    """TorchAO MX tensor with an identity VJP across dequantization.

    For AOTAutograd training, compile the producer and dequantizing consumer
    together. When the packed value crosses the compiled graph boundary, AOT
    may infer a packed tangent despite the dense gradient from dequantization.
    """

    @property
    def payload(self) -> torch.Tensor:
        return self.qdata

    @property
    def scales(self) -> torch.Tensor:
        """The E8M0 codes as a zero-copy uint8 view."""
        return self.scale.view(torch.uint8)

    def dequantize(self, output_dtype: torch.dtype | None = None) -> torch.Tensor:
        """Decode the packed value and pass dense gradients to its producer."""
        return _DequantizeQKMXFP8.apply(self, output_dtype or self.dtype)


class _DequantizeQKMXFP8(torch.autograd.Function):
    @staticmethod
    def forward(value: QKMXFP8Tensor, output_dtype: torch.dtype) -> torch.Tensor:
        # E8M0 spans a wider exponent range than FP16. Scale in FP32 before
        # casting so representable outputs survive even for small scale codes.
        blocks = value.qdata.float().unflatten(-1, (-1, value.block_size))
        scale = value.scale.float().unsqueeze(-1)
        return (blocks * scale).flatten(-2).to(output_dtype)

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        ctx.input_dtype = inputs[0].dtype

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output.to(ctx.input_dtype), None


def make_qk_mxfp8_tensor(
    payload: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype
) -> QKMXFP8Tensor:
    """Wrap E4M3 data and one uint8 E8M0 code per 32 values on the last axis."""
    if payload.dtype != torch.float8_e4m3fn or scales.dtype != torch.uint8:
        raise TypeError("QK MXFP8 requires E4M3FN data and uint8 E8M0 codes")
    if dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError("QK MXFP8 logical dtype must be BF16, FP16, or FP32")
    if payload.device != scales.device:
        raise ValueError("QK MXFP8 data and scales must share a device")
    if payload.ndim == 0 or payload.shape[-1] % 32:
        raise ValueError("QK MXFP8 data must have a block-aligned last axis")
    if scales.shape != (*payload.shape[:-1], payload.shape[-1] // 32):
        raise ValueError("QK MXFP8 requires one E8M0 code per block of 32 values")
    return QKMXFP8Tensor(
        payload,
        scales.view(torch.float8_e8m0fnu),
        torch.float8_e4m3fn,
        32,
        dtype,
        KernelPreference.AUTO,
        None,
        False,
    )


__all__ = ["QKMXFP8Tensor", "make_qk_mxfp8_tensor"]
