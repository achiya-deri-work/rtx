"""D512 output projection. Compute only NVFP4 dW operands alongside MXFP8 dX."""

import cutlass
import torch
from cutlass import Float32, Int32, cute
from torch import Tensor

from rtx import experimental_dense_inductor as ind
from rtx import experimental_direct_projection as direct
from rtx.experimental_ms_eden import _launch_paired
from rtx.fp4 import _check_sm12x
from rtx.fp8_bwd import _launch_dx_out
from rtx.kernels.eden_direct import RoundAxes, RoundBoth
from rtx.kernels.eden_dual_gradient import GuardedDualGradient
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_e32 import Seeded
from rtx.kernels.situ_eden import prepare


class ColumnGradient(GuardedDualGradient):
    """Keep the shared transpose, omit the row codec and both row stores."""

    @cute.jit
    def wide_eden(
        self,
        values,
        signs,
        packed,
        tmp,
        start,
        rotate: cutlass.Constexpr = True,
        presigned: cutlass.Constexpr = False,
    ):
        result = Int32(0)
        if cutlass.const_expr(presigned):
            result = GuardedDualGradient(True, False).wide_eden(
                values, signs, packed, tmp, start, rotate=False, presigned=True
            )
        return result


class ColumnRound(RoundAxes):
    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        self.columns(x, args, m, k).launch(
            grid=(self.rounding.second.extra + m * k // 2048, 1, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def columns(self, x, args, m: Int32, k: Int32):
        xt, xa, tw, peak, key, aw, fw = args
        count = self.rounding.second.extra
        block = cute.arch.block_idx()[0]
        if block < count:
            self.rounding.emit(tw, peak, key, aw, fw, block, Float32(1 / 128), True)
        else:
            scratch = cutlass.memory.SmemAllocator().allocate_tensor(
                Float32, cute.make_layout(2048)
            )
            self.column(x, xt, xa, Float32(1 / 128), m, k, block - count, scratch)


def pack(y, x, seed):
    m, n = y.shape
    d = x.shape[1]
    direct._aligned(m, n, d)
    direct._check_buffers(
        y.device,
        [y, x, seed],
        [((m, n), torch.bfloat16), ((m, d), torch.bfloat16), ((2,), torch.int32)],
    )
    _check_sm12x(y.device)
    if y.data_ptr() % 16:
        y = y.clone()
    if x.data_ptr() % 32:
        x = x.clone()
    qw, tw = direct._alloc(y, n, m, eden=True)
    peaks = y.new_empty(2, dtype=torch.float32)
    partial = peaks.new_empty(2 * (m * n // 4096))
    # The dead qx/tx parameters are never accessed by the row specialization.
    launch(
        ColumnGradient(True, False),
        m,
        n,
        y,
        peaks,
        peaks,
        qw,
        tw,
        qw,
        tw,
        partial,
        peaks,
    )
    xt, xa = direct._alloc(x, d, m)
    aw = tw.new_empty(tw.shape, dtype=torch.float8_e4m3fn)
    fw = peaks.new_empty(2)
    # Preserve the reserved sign draws AND the skipped row scale counters.
    right = Seeded(prepare("partner_z", *tw.shape, pack_scales=True), 256 + m * n // 16)
    launch(
        ColumnRound(RoundBoth(right, right)),
        m,
        d,
        x,
        xt,
        xa,
        tw,
        peaks[1:],
        seed,
        aw,
        fw,
    )
    return qw, xt, aw, xa, fw


MODES = ("serial", "paired", "dx_first", "gemms", "dw_first")


def compute(y, x, w, seed, key, mode):
    if mode not in MODES or x.shape != (8192, 512) or w.shape != (512, 512):
        raise ValueError("Expected a D512 output projection and a valid launch mode")
    direct._check_buffers(
        y.device, [w, y], [((512, 512), torch.bfloat16), ((8192, 512), torch.bfloat16)]
    )
    dx, dw = torch.empty_like(x), torch.empty_like(w)

    def input_grad():
        _launch_dx_out(y, x, w, key, dx)

    def weight_grad():
        direct._prepared(*pack(y, x, seed), "64x64", dw)()

    if mode == "serial":
        weight_grad()
        input_grad()
    elif mode in ("paired", "dx_first"):
        _launch_paired(
            input_grad,
            weight_grad,
            [x, y, seed, dw],
            y.device,
            caller_first=mode == "dx_first",
        )
    else:
        args = pack(y, x, seed)
        run = direct._prepared(*args, "64x64", dw)
        _launch_paired(
            input_grad, run, [*args, dw], y.device, caller_first=mode == "gemms"
        )
    return dx, dw


@torch.library.custom_op(
    "rtx_study::output_columns", mutates_args=(), device_types="cuda"
)
def columns(
    y: Tensor, x: Tensor, w: Tensor, seeds: Tensor, index: int, key: str, mode: str
) -> tuple[Tensor, Tensor]:
    return compute(y, x, w, ind._key(seeds, index, y.device), key, mode)


@columns.register_fake
def fake(y, x, w, seeds, index, key, mode):
    return torch.empty_like(x), torch.empty_like(w)
