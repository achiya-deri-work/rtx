"""Packed training products. Only the shape and gradient edge belong to the leaf."""

from dataclasses import replace

import torch

from .. import fp4, fp8


def mx_pair(w, mode, interleave, out=None):
    from .._moe_prepared import DEFAULT_QUANT, prepare

    a = w.unsqueeze(0)
    row, col = prepare(
        ((a, "row", interleave), (a, "transpose", False)),
        replace(DEFAULT_QUANT, scale_layout="row_major"),
        transpose_mode=mode,
        outputs=None if out is None else (out[:2], out[2:]),
    )
    return tuple(v[0] for v in (*row, *col))


def mx_product(x, q, s, key):
    return fp8._mxfp8_linear_dynamic_x_prequant_w_op(x, q, s, q.shape[0], x.shape[1], "row_major", key)


def nv_product(x, q, s, outer, request):
    n, k = q.shape[0], x.shape[1]
    scale = fp4._current_tensor_scale(x)
    key = fp4._packed_inference_config_key_from_dims(x.shape[0], n, k, x.device, False, request)
    return fp4._nvfp4_linear_dynamic_x_prequant_w_op(
        x, q, s, scale, outer * scale, n, k, "row_major", key
    )


@torch.library.custom_op("rtx::optim_parallel", mutates_args=(), device_types="cuda")
def _parallel(
    dy: torch.Tensor,
    x: torch.Tensor,
    edge: torch.Tensor,
    tq: torch.Tensor,
    ts: torch.Tensor,
    dx_key: str,
    dw_key: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    from ..fp8_bwd import _launch_dw_out
    from ..mlp import _overlap_stream

    with torch.cuda.device(x.device):
        caller = torch.cuda.current_stream()
        side = _overlap_stream(x.device.index, caller.cuda_stream)
        grad = x.new_empty(edge.shape)
        side.wait_stream(caller)
        try:
            with torch.cuda.stream(side):
                _launch_dw_out(dy, x, edge, dw_key, grad)
            dx = mx_product(dy, tq, ts, dx_key)
        finally:
            caller.wait_stream(side)
        return dx, grad


@_parallel.register_fake
def _parallel_fake(dy, x, edge, tq, ts, dx_key, dw_key):
    return torch.empty_like(x), x.new_empty(edge.shape)


def gradients(dy, x, edge, tq, ts, mx, dw, needs):
    from ..fp8_bwd import _mxfp8_dw_compiler_visible

    _, dx_key, overlap = mx
    if overlap and needs[0] and needs[1]:
        return _parallel(dy, x, edge, tq, ts, dx_key, dw)
    dx = mx_product(dy, tq, ts, dx_key) if needs[0] else None
    grad = _mxfp8_dw_compiler_visible(dy, x, edge, dw) if needs[1] else None
    return dx, grad


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, edge, q, s, tq, ts, outer, mx, nv, dw):
        ctx.save_for_backward(x, edge, tq, ts)
        ctx.mx, ctx.dw = mx, dw
        if outer is not None:
            return nv_product(x, q, s, outer, nv)
        return mx_product(x, q, s, mx[0])

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, edge, tq, ts = ctx.saved_tensors
        dx, dw = gradients(dy.contiguous(), x, edge, tq, ts, ctx.mx, ctx.dw, ctx.needs_input_grad)
        return (dx, dw) + (None,) * 8


@torch.library.custom_op("rtx::optim_direct_pair", mutates_args=(), device_types="cuda")
def direct_pair(x: torch.Tensor, weight: bool) -> list[torch.Tensor]:
    from ..experimental_situ_eden import _aligned, _check_buffers
    from ..kernels.eden_direct import SaveOne
    from ..kernels.mxfp8_saved import launch

    m, k = x.shape
    _aligned(m, k)
    _check_buffers(x.device, [x], [(x.shape, torch.bfloat16)])
    out = _empty_pair(x, weight)
    launch(SaveOne(weight), m, k, x if x.data_ptr() % 32 == 0 else x.clone(), *out)
    return out


@direct_pair.register_fake
def _empty_pair(x, weight):
    from ..experimental_situ_eden import _alloc

    return [*_alloc(x, *x.shape), *_alloc(x, *x.T.shape), x.new_empty(2, dtype=torch.float32)]


@torch.library.custom_op("rtx::optim_projection_panels", mutates_args=(), device_types="cuda")
def _panels(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    f: torch.Tensor,
    tile: str,
    rows: int,
) -> torch.Tensor:
    from ..experimental_direct_projection import _prepared

    if rows <= 0 or rows % 128 or a.size(0) % rows or sa.size(0) != a.size(0):
        raise ValueError("Expected whole aligned panels")
    out = _panels_fake(a, b, sa, sb, f, tile, rows)
    with torch.cuda.device(a.device):
        for i in range(0, len(a), rows):
            r = slice(i, i + rows)
            _prepared(a[r], b, sa[r], sb, f, tile, out[r])()
    return out


@_panels.register_fake
def _panels_fake(a, b, sa, sb, f, tile, rows):
    return a.new_empty((a.size(0), b.size(0)), dtype=torch.bfloat16)


class _Direct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, edge, q, s, tq, ts, tiles):
        from ..experimental_direct_projection import _gemm

        qx, sx, xt, st, f = direct_pair(x, False)
        ctx.tiles = tiles
        ctx.save_for_backward(xt, st, tq, ts)
        if isinstance(tiles[0], tuple):
            return _panels(qx, q, sx, s, f, *tiles[0])
        return _gemm(qx, q, sx, s, f, tiles[0])

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        from ..experimental_direct_projection import (
            _direct_axes,
            _direct_products,
            _gemm,
        )

        xt, st, tq, ts = ctx.saved_tensors
        draws = torch.rand(dy.numel() // 8 + 256, device=dy.device, dtype=torch.float32)
        qx, ax, qw, aw, fx, fw = _direct_axes(dy.contiguous(), draws[256:], [])
        if ctx.tiles[3] != "serial" and all(ctx.needs_input_grad[:2]):
            dx, dw = _direct_products(
                [qx, tq, ax, ts, fx],
                [qw, xt, aw, st, fw],
                ctx.tiles[1],
                ctx.tiles[2],
                ctx.tiles[3] == "dx_first",
            )
            return dx, dw, None, None, None, None, None
        dx = _gemm(qx, tq, ax, ts, fx, ctx.tiles[1]) if ctx.needs_input_grad[0] else None
        dw = _gemm(qw, xt, aw, st, fw, ctx.tiles[2]) if ctx.needs_input_grad[1] else None
        return (dx, dw) + (None,) * 5


def _direct_input(a, width):
    """Pad only the projection rows. Slicing its output zero-extends dY for dW."""
    m, k = a.shape
    tail = -m % 128
    if not m or (m + tail) * max(k, width) >= 2**31:
        raise ValueError("Direct projection requires nonempty rows and 32-bit addressing")
    return torch.nn.functional.pad(a, (0, 0, 0, tail)) if tail else a


class Matrix:
    def __init__(self, weight, kind, tuning):
        self.kind, self.edge = kind, weight
        self.interleave = False
        self.vec = 4
        self.writer = None
        self.region = None
        self.gate = ""
        self.mode = "staged"
        self.tiles = ("plain", "plain", "64x128", "serial")
        mode, policy, root = tuning
        # The training search times actual forward/dX schedules, including
        # overlap with dW. Never start a nested inference search here.
        self.mx = fp8._intern_prequant_config(fp8.DEFAULT_MXFP8_INFERENCE_CONFIG)
        self.nv = fp4._intern_autotune_request(mode, policy, root)
        self.dw = fp8._backward_config_key("off", None, None)

    def publish(self, w):
        from .._moe_prepared import DEFAULT_QUANT, prepare

        if self.kind == "mxfp8":
            mx_pair(w, self.mode, self.interleave, self.data)
        elif self.region:
            from ._regional import pack

            q, s, tq, ts, f = self.data
            pack(w, self.writer or fp4._resolve_forward_config(self.region), True, (q, s, f))
            prepare(
                ((w.unsqueeze(0), "transpose", False),),
                replace(DEFAULT_QUANT, scale_layout="row_major"),
                transpose_mode=self.mode,
                outputs=((tq, ts),),
            )
        elif self.kind == "direct":
            from ..kernels.eden_direct import SaveOne
            from ..kernels.mxfp8_saved import launch

            launch(SaveOne(True), *w.shape, w, *self.data, w.new_empty(2, dtype=torch.float32))
        else:
            return False
        torch.autograd.graph.increment_version(self.data)
        return True

    def pack(self, w):
        if self.kind == "direct":
            return tuple(direct_pair(w, True)[:4])
        if self.kind == "rht16":
            from .._frozen_eden import _fixed_operand

            return _fixed_operand(w, True)[:2]
        if self.kind == "mxfp8":
            return mx_pair(w, self.mode, self.interleave)
        from .._moe_prepared import DEFAULT_QUANT, prepare

        ((qt, st),) = prepare(
            ((w.unsqueeze(0), "transpose", False),),
            replace(DEFAULT_QUANT, scale_layout="row_major"),
            transpose_mode=self.mode,
        )
        if self.region:
            from ._regional import pack

            q, s, f = pack(w, self.writer or fp4._resolve_forward_config(self.region), True)
            return q, s, qt[0], st[0], f
        packed = fp4.quantize_nvfp4(w)
        # The public quantizer keeps its input alive for asynchronous launches.
        # Keep the payload storage only. Updates and reads share the caller stream.
        return (
            packed.qdata.detach(),
            packed.scale.detach(),
            qt[0],
            st[0],
            fp4.nvfp4_tensor_scale(packed).reshape(1).detach(),
        )

    def __call__(self, x):
        edge = self.edge
        if x.shape[-1] != edge.shape[1] or x.dtype != torch.bfloat16 or x.device != edge.device:
            raise ValueError("Packed training needs matching BF16 activations on the weight device")
        a = x.reshape(-1, x.shape[-1]).contiguous()
        m = a.size(0)
        if self.kind == "direct":
            a = _direct_input(a, edge.size(0))
            seed = self.tiles
        elif self.kind == "rht16":
            seed = (True, "", False, False)
        else:
            seed = (self.region, (self.mx, self.mx, False))
        opt = self.search.select(self, a, seed, self._apply)
        out = self._apply(a, opt, None)
        if a.size(0) != m:
            out = out[:m]
        return out.view(*x.shape[:-1], -1)

    def _apply(self, a, opt, route):
        edge = self.edge
        dw = (
            self.search.dw(a, edge, self.dw, transpose=self.data[2:4] if a.requires_grad else None)
            if self.kind in ("mxfp8", "nvfp4")
            else self.dw
        )
        if self.region:
            from ._regional import Regional

            out = Regional.apply(a, edge, *self.data, opt[0], self.gate, opt[1], dw)
        elif self.kind == "direct":
            out = _Direct.apply(a, edge, *self.data, opt)
        elif self.kind == "rht16":
            from ..experimental_eden_projection import _Projection

            out = _Projection.apply(a, edge, opt[0], self.data, True, *opt[1:], False)
        else:
            out = _Linear.apply(
                a,
                edge,
                *self.data[:4],
                self.data[4] if len(self.data) > 4 else None,
                opt[1],
                self.nv,
                dw,
            )
        return out


class _Join(torch.autograd.Function):
    """A joint projection with separate optimizer leaves and no dense cat in forward."""

    @staticmethod
    def forward(ctx, *edges):
        ctx.widths = tuple(w.size(0) for w in edges)
        return edges[0].new_zeros(()).expand(sum(ctx.widths), edges[0].size(1))

    @staticmethod
    def backward(ctx, grad):
        return grad.split(ctx.widths, dim=0)


class Stack(Matrix):
    """Joint QKV or KV. Each logical matrix retains its own master and update."""

    def __init__(self, edges, tuning, kind="mxfp8"):
        super().__init__(edges[0], kind, tuning)
        self.edges = edges
        self.widths = tuple(w.size(0) for w in edges)

    def pack(self, *weights):
        return super().pack(torch.cat(weights))

    def publish(self, *weights):
        return super().publish(torch.cat(weights))

    def project(self, x, start, count):
        edges = self.edges[start : start + count]
        if x.dtype != torch.bfloat16 or x.device != self.edge.device or x.size(-1) != self.edge.size(1):
            raise ValueError("Expected matching BF16 projection input")
        edge = edges[0] if count == 1 else _Join.apply(*edges)
        q, s, tq, ts = self.data
        if count != len(self.edges):
            # An individual child call or switching a general self-attention
            # module to cross-attention only needs a slice of the packed bank.
            lo = sum(self.widths[:start])
            hi = lo + edge.size(0)
            q, s = q[lo:hi], s[lo:hi]
            if self.kind == "direct":
                # E2M1 payloads hold two values per byte. Swizzled scale
                # tiles are contiguous at 128-channel boundaries.
                tq = tq[:, lo // 2 : hi // 2].contiguous()
                ts = (
                    ts.view(ts.size(0) // 128, -1, 1024)[:, lo // 128 : hi // 128]
                    .contiguous()
                    .view(ts.size(0), -1)
                )
            else:
                tq, ts = tq[:, lo:hi].contiguous(), ts[:, lo // 32 : hi // 32].contiguous()
        a = x.reshape(-1, x.size(-1)).contiguous()
        # Timing captures on a private stream. Never retain _Join's
        # producer graph from the caller's stream inside a timing graph.
        trial_edge = (
            edge.detach().requires_grad_()
            if not torch.compiler.is_compiling()
            and self.search.mode != "off"
            and torch.is_grad_enabled()
            and not torch.is_inference_mode_enabled()
            else edge
        )
        if self.kind == "direct":

            m = a.size(0)
            a = _direct_input(a, edge.size(0))

            def project_direct(value, option, route):
                return _Direct.apply(value, trial_edge, q, s, tq, ts, option)

            schedule = self.search.select(self, a, self.tiles, project_direct, joined=trial_edge)
            out = _Direct.apply(a, edge, q, s, tq, ts, schedule)
            return (out[:m] if m != a.size(0) else out).view(*x.shape[:-1], edge.size(0))
        dw = self.search.dw(a, edge, self.dw, transpose=(tq, ts) if a.requires_grad else None)

        def run(value, option, route):
            return _Linear.apply(value, trial_edge, q, s, tq, ts, None, option[1], self.nv, dw)

        seed = (None, (self.mx, self.mx, False))
        option = self.search.select(self, a, seed, run, joined=trial_edge)
        out = _Linear.apply(a, edge, q, s, tq, ts, None, option[1], self.nv, dw)
        return out.view(*x.shape[:-1], edge.size(0))


class Part:
    def __init__(self, stack, i):
        self.stack = stack
        self.i = i

    def __call__(self, x):
        return self.stack.project(x, self.i, 1)
