"""Numerical oracle for sharing a 32x32 RMSNorm output tile across MLP GEMMs."""

import torch


def roundtrip(z, mode):
    """Decode after one MXFP8 rounding, for ordinary finite BF16 activations."""
    rows, width = z.shape
    if rows % 32 or width % 32 or z.dtype != torch.bfloat16:
        raise ValueError("expected complete 32x32 BF16 tiles")
    axes = {"square": (1, 3), "row": (3,), "column": (1,)}[mode]
    tiles = z.reshape(rows // 32, 32, width // 32, 32)
    peak = tiles.abs().amax(dim=axes, keepdim=True).float()
    # Same infinity rounding as the CuTe packer. 448 = 1.75 * 2**8.
    bits = peak.contiguous().view(torch.int32)
    exponent = (bits >> 23) - 135 + ((bits & 0x7FFFFF) > 0x600000)
    scale = exponent.clamp_min(-126).float().exp2()
    payload = (tiles.float() / scale).to(torch.float8_e4m3fn)
    return (payload.float() * scale).bfloat16().reshape_as(z)


# Keep the E4M3 round trip opaque to Inductor so precision casts survive fusion.
@torch.library.custom_op("rtx_study::square_mlp", mutates_args=())
def _square(z: torch.Tensor, mode: str) -> torch.Tensor:
    return roundtrip(z, mode)


@_square.register_fake
def _fake_square(z, mode):
    return torch.empty_like(z)


def square_ste(z, mode="square"):
    return _square(z.detach(), mode) + (z - z.detach())
