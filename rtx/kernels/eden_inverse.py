"""Experimental two-term reciprocal for normal positive E8M4 divisors."""

from cutlass import Float32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm


@cute.jit
def split_inverse(d):
    # Keep the residual positive even if the estimate rounded up. The two
    # signed products then agree at zero, including a negative zero input.
    return nvvm.inline_ptx_hl(
        "{.reg .f32 r,h,t; .reg .b32 i; rcp.approx.ftz.f32 r, {$r0}; "
        "mov.b32 i, r; sub.u32 i, i, 2; mov.b32 h, i; mov.b32 {$w0}, h; neg.f32 t, h; "
        "fma.rn.f32 t, t, {$r0}, 0f3f800000; mul.rn.f32 {$w1}, h, t;}",
        write_only_types=[Float32, Float32],
        read_only_args=[d],
    )


@cute.jit
def divide(x, hi, lo):
    return nvvm.inline_ptx_hl(
        "{.reg .f32 t; mul.rn.f32 t, {$r0}, {$r2}; fma.rn.f32 {$w0}, {$r0}, {$r1}, t;}",
        write_only_types=[Float32],
        read_only_args=[x, hi, lo],
    )
