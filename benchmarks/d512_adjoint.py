"""Dense RHT16 SiTU backward with one reusable FP32 dHidden panel."""

from contextlib import contextmanager
from unittest.mock import patch

import torch

from rtx import experimental_situ_eden as nv
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_eden_adjoint import (
    CorrectedDerivative,
    Derivative,
    compile_hidden,
)


def offsets(m, rows):
    if (
        m not in (8192, 16384, 32768)
        or rows not in (2048, 4096, 8192, 16384, 32768)
        or m % rows
    ):
        raise ValueError("Invalid token panel")
    return range(0, m, rows)


@torch.library.custom_op(
    "rtx_experimental::d512_token_panel", mutates_args=(), device_types="cuda"
)
def panel(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    f: torch.Tensor,
    aux: list[torch.Tensor],
    rows: int,
    corrected: bool,
    stream: bool,
) -> list[torch.Tensor]:
    m = a.shape[0]
    h, k = 1280, 512
    starts = offsets(m, rows)
    eq, pre, sx, sw = aux
    nv._check_sm12x(a.device)
    nv._check_buffers(
        a.device,
        [a, b, sa, sb, f, *aux],
        [
            ((m, k // 2), torch.uint8),
            ((h, k // 2), torch.uint8),
            ((m, k // 16), torch.float8_e4m3fn),
            ((h, k // 16), torch.float8_e4m3fn),
            ((2,), torch.float32),
            ((m,), torch.float32),
            ((m, 2 * h), torch.bfloat16),
            ((128,), torch.float32),
            ((128,), torch.float32),
        ],
    )
    if pre.data_ptr() % 32 or any(t.data_ptr() % 16 for t in (a, b, sa, sb, sx)):
        raise ValueError("Unaligned adjoint")
    with torch.cuda.device(a.device):
        qx, tx, qw, tw = fake(a, b, sa, sb, f, aux, rows, corrected, stream)
        kernel = compile_hidden(rows, h, k)
        dz = a.new_empty((rows, h), dtype=torch.float32)
        derivative = (CorrectedDerivative if corrected else Derivative)(
            "paired",
            32,
            threads=256,
            vpl=16,
            rotation_size=16,
            refine=True,
            wide_loads=True,
            capacity=m,
            stream_reads=stream,
        )
        for start in starts:
            region = slice(start, start + rows)
            kernel(
                nv._packed_fp4_view(a[region]),
                nv._packed_fp4_view(b),
                sa[region].view(rows // 128, k // 128, 1024),
                sb.view(h // 128, k // 128, 1024),
                dz,
                f,
            )
            # Signs repeat every 128 rows. dW columns keep the full token
            # stride, so shift only the base of each flat output view.
            launch(
                derivative,
                rows,
                h,
                dz,
                eq[region],
                pre[region],
                sx,
                sw,
                qx[region],
                tx[region],
                qw.view(-1)[start // 2 :],
                tw.view(-1)[start // 16 :],
            )
        return [qx, tx, qw, tw]


@panel.register_fake
def fake(a, b, sa, sb, f, aux, rows, corrected, stream):
    return nv._product_fake(a, b, sa, sb, f, aux, "adjoint_paired_wide", 16)


@contextmanager
def dispatch(rows, corrected=False, stream=False):
    product = nv._product

    def replaced(
        a,
        b,
        sa,
        sb,
        factors,
        aux,
        mode,
        warps,
        k128=False,
        experts=1,
        rotation_size=128,
        reuse_gate=False,
        save_pre=True,
    ):
        if mode == "adjoint_paired_wide" and rows:
            if experts != 1 or rotation_size != 16 or reuse_gate or len(aux) != 4:
                raise ValueError("Expected dense RHT16")
            return panel(a, b, sa, sb, factors, aux, rows, corrected, stream)
        return product(
            a,
            b,
            sa,
            sb,
            factors,
            aux,
            mode,
            warps,
            k128,
            experts,
            rotation_size,
            reuse_gate,
            save_pre,
        )

    with patch.object(nv, "_product", replaced):
        yield
