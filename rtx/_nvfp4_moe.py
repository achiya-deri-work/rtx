"""Prepared routed experts with exact NVFP4 forward state and MXFP8 adjoints."""

from dataclasses import replace

import torch
from torch.nn import functional as F

from ._grouped_lowp import _mm
from ._moe_execution import Builder, allocate, execute, layout


def _striped_backward(n, d, e, c, k, h):
    return (d, e, k, h) == (768, 60, 4, 256) and (n, c) in (
        (15360, 1024), (30720, 2048), (30720, 2176)
    )


def _panel_schedule(n, d, e, c, k, h):
    """Full top-four panels only. Return slot panel and expert group size."""
    if n * k != e * c or k != 4:
        return None
    return {
        (1024, 100, 1024, 256): (128, 20),
        (768, 60, 2048, 256): (256, 12),
        (512, 32, 512, 128): (512, 32),
    }.get((d, e, c, h))


class NVBuilder(Builder):
    def _panel_backward(self, saved_weights=False, product_mode="dense"):
        n, d, e, c, _, h = self.shape
        schedule = _panel_schedule(*self.shape)
        if schedule is None:
            raise ValueError("Unsupported full NVFP4 expert panel")
        rows, group = schedule
        p = self.config.prepared
        if p.physical_capacity(c) != c or p.down_dw_splits != 1 or p.gate_dw_splits != 1:
            raise ValueError("Expected unpadded expert panels and direct weight gradients")
        if saved_weights:
            # Forward supplies both transposed weight pairs after the saved output.
            qdt, qgut = (-11, -12), (-13, -14)
        else:
            if d in (512, 768):
                quant = replace(p.quant, num_warps=8, transposed_tile_rows=64)
                self.config = replace(self.config, prepared=replace(p, quant=quant))
            qdt, qgut = self.prepare((
                (-3, e, d, h, "transpose", False, False),
                (-2, e, 2 * h, d, "transpose", False, False),
            ))
        index = self.tensor((e * c, 1), torch.int32)
        dr = self.tensor((e, c), torch.float32, output=True)
        qdy, qdyt, qxt = self.pair(c, d), self.pair(d, c), self.pair(d, c)
        self.step("nvfp4_moe_backward", "compile_route_panels", (*self.shape[:5], rows),
                  (-1, -7, -4, -6, -5, index, -10, dr, *qdy, *qdyt, *qxt))
        # One group owns the transient derivative and three packed matrices.
        # Keep the whole input adjoint until its token reduction.
        dh = self.tensor((group * c, h))

        def pair(rows, cols):
            return (self.tensor((group * rows, cols), torch.float8_e4m3fn),
                    self.tensor((group * rows, cols // 32), torch.uint8))

        qp = pair(c, 2 * h)
        qpt = pair(2 * h, c)
        qht = (-15, -16) if product_mode == "packed" else pair(h, c)
        dxg = self.tensor((e * c, d))
        dgu = self.tensor((e * 2 * h, d), output=True)
        dd = self.tensor((e * d, h), output=True)
        self.step("nvfp4_moe_backward", "compile_backward_groups", (e, c, d, h, group, p, product_mode),
                  (qdy, qdt, qgut, qdyt, qxt, -8, -9, dh, qp, qpt, qht, dxg, dgu, dd))
        dx = self.tensor((n, d), output=True)
        self.movement(dxg, dx, "dx")
        self.outputs = [dx, dgu, dd, dr]
        return self

    def movement(self, source, out, kind, extra=None, auxiliary=None):
        if kind == "route_grad" and self.phase.endswith(("_fast", "_local")):
            _, d, e, c, _, _ = self.shape
            cs = self.config.prepared.physical_capacity(c)
            self.step(
                "nvfp4_moe_backward",
                "compile_route_from_index",
                (e, d, c, cs),
                (source, self.route_index, extra, auxiliary),
            )
            return
        super().movement(source, out, kind, extra, auxiliary)

    def build(self):
        n, d, e, c, k, h = self.shape
        if self.phase == "nvfp4_backward_panels":
            return self._panel_backward()
        if self.phase == "nvfp4_backward_panels_saved_product":
            return self._panel_backward(True, "packed")
        if self.phase == "nvfp4_backward_panels_saved_weights":
            return self._panel_backward(True, "recompute")
        # Reuse the same route and GEMM schedule, including early dX.
        recompute = self.phase.endswith("_recompute")
        self.phase = self.phase.removesuffix("_recompute")
        cs = self.config.prepared.physical_capacity(c)
        if self.phase == "nvfp4_gather":
            self.movement(-1, self.tensor((e * cs, d), output=True), "gather")
            return self
        if self.phase == "nvfp4_combine":
            self.movement(
                -7, self.tensor((n, d), torch.float32, output=True), "combine"
            )
            return self
        published = self.phase == "nvfp4_backward_dual_published"
        if published:
            self.phase = "nvfp4_backward_dual"
        fast = self.phase.endswith("_fast")
        base = self.phase.removesuffix("_striped").removesuffix("_local")
        if base.removesuffix("_fast").removesuffix("_dot") not in (
            "nvfp4_backward",
            "nvfp4_backward_situ",
            "nvfp4_backward_dual",
        ):
            raise ValueError("Invalid routed phase")
        # Inputs after dY are original rounded gate/up, product and output.
        # The route gradient must use the actual FP4 forward projection.
        self.save_output = True
        if fast:
            # Change the transpose tile only for the two backward weights.
            p = self.config.prepared
            quant = replace(p.quant, num_warps=8, transposed_tile_rows=64)
            self.config = replace(self.config, prepared=replace(p, quant=quant))
        qdt, qgut = ((-12, -13), (-14, -15)) if published else self.prepare(
            (
                (-3, e, d, h, "transpose", False, False),
                (-2, e, 2 * h, d, "transpose", False, False),
            )
        )
        index = self.route_index = self.tensor((e * cs, 1), torch.int32)
        # Validate each slot once in the route-gradient warp. All 24
        # feature tiles reuse its index without another metadata launch.
        local = self.phase.endswith("_local")
        striped = self.phase.endswith("_striped")
        route_first = striped or (local and d == 768 and c == cs and c in (512, 1024) and k == 4)
        panels = striped and c == cs and n * k == e * c and _striped_backward(*self.shape)
        dr = self.tensor((e, c), torch.float32, output=True) if route_first else None
        if route_first and not panels:
            self.step(
                "nvfp4_moe_backward",
                "compile_route_from_index",
                (e, d, c, cs, n, k, 128 if striped else 0),
                (-7, index, self.saved_output_ref(), dr, -4, -6),
            )
        qdy, qdyt, qxt = self.pair(cs, d), self.pair(d, cs), self.pair(d, cs)
        extra = ()
        if self.phase.endswith("_dot"):
            self.route_partials = self.tensor((e * cs, d // 32), torch.float32)
            extra = (-10, self.route_partials)
        if panels:
            self.step(
                "nvfp4_moe_backward",
                "compile_route_panels",
                (n, d, e, c, k),
                (-1, -7, -4, -6, -5, index, self.saved_output_ref(), dr, *qdy, *qdyt, *qxt),
            )
        else:
            self.step(
                "mxfp8_moe_saved",
                "compile_prepare",
                (n, d, e, c, k, cs, False, bool(extra), route_first, 4 if striped else 0),
                (-1, -7, -4, -6, -5, index, *qdy, *qdyt, *qxt, *extra),
            )
        if local and not route_first:
            dr = self.route_gradient(None, None, index, True)
        dh = self.tensor((e * cs, h))
        self.gemm(qdy, qdt, dh, "down_dx", cs, h, d)
        qp, qpt = self.pair(cs, 2 * h), self.pair(2 * h, cs)
        dual = self.phase.startswith("nvfp4_backward_dual")
        # Slots 9 and 11 carry the token-axis MXFP8 pair. Keep the saved
        # projection in slot 10 for every route-gradient implementation.
        qht = (-9, -11) if dual else self.pair(h, cs)
        self.step(
            "mxfp8_moe_saved",
            "compile_derivative",
            (e, cs, h, False, True, self.phase.startswith("nvfp4_backward_situ"), dual, recompute),
            (dh, -8, -8, -9, -9, *qp, *qpt, *qht),
        )
        return self.finish_backward(
            None, None, qp, qpt, qht, qgut, qxt, qdyt, index, True, dw_route=dr
        )


@torch.compiler.assume_constant_result
def _config(k):
    from .autotune.pingpong import experts
    from .moe import DEFAULT_MOE_CONFIG, _config_key

    cfg = DEFAULT_MOE_CONFIG
    engine = "token" if k <= 32 else "scalar"
    cfg = replace(
        cfg,
        prepared=replace(cfg.prepared, capacity_multiple=128),
        dx_reduce_engine=engine,
        combine_reduce_engine=engine,
    )
    return _config_key(experts(cfg))


def _run(shape, config, phase, args):
    key, types, sizes, views, outputs = layout(shape, config, phase)
    buffers = allocate(args[0], types, sizes, views)
    execute(args, buffers, key)
    return tuple(buffers[i] for i in outputs)


class _Prepared(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x,
        gu,
        down,
        ids,
        weights,
        inverse,
        mode,
        activation,
        gu_peak,
        down_peak,
        route_dot,
        outer,
        swiglu_pack,
        gu_data,
        gu_scales,
        down_data,
        down_scales,
        token,
        token_scales,
        fast_backward,
        bf16_residual,
        ordered_norm,
        residual,
        norm_gain,
    ):
        from .fp4 import _outer_tensor_scale

        n, d = x.shape
        e, c = ids.shape
        k, h = inverse.size(1), down.size(2)
        shape = ctx.shape = (n, d, e, c, k, h)
        cfg = ctx.cfg = _config(k)
        args = [x, gu.flatten(0, 1), down.flatten(0, 1), ids, weights, inverse]
        if swiglu_pack == "epilogue":
            pre, product, maxima = _gate_glu(
                x, gu, ids, inverse, outer[:2], activation, token, token_scales
            )
        elif outer is not None:
            pre = _gate(
                x,
                gu,
                ids,
                inverse,
                outer[:2],
                mode,
                gu_data,
                gu_scales,
                token,
                token_scales,
            )
        elif mode == "dense":
            (gathered,) = _run(shape, cfg, "nvfp4_gather", args)
            pre = _mm(gathered.view(e, -1, d), gu, True)
        else:
            factors = torch.cat(
                (
                    _outer_tensor_scale(x, "power2"),
                    _outer_tensor_scale(gu if gu_peak is None else gu_peak, "power2"),
                )
            )
            pre = _gate(x, gu, ids, inverse, factors, mode)
        ctx.phase = "nvfp4_backward_situ" if activation == "situ" else "nvfp4_backward"
        product_scales = None
        if swiglu_pack == "power2_mxfp8":
            ctx.phase = "nvfp4_backward_dual"
        if route_dot:
            ctx.phase += "_dot"
        elif fast_backward:
            ctx.phase += "_fast"
        elif (ctx.phase == "nvfp4_backward" and swiglu_pack == "separate"
              and _panel_schedule(*shape) is not None):
            ctx.phase += "_panels"
        elif ctx.phase == "nvfp4_backward" and _striped_backward(*shape):
            ctx.phase += "_striped"
        elif d == 768 and c in (512, 1024) and k == 4:
            ctx.phase += "_local"
        if swiglu_pack == "recompute":
            ctx.phase += "_recompute"
        if swiglu_pack not in ("separate", "recompute", "epilogue"):
            weight_scale = (
                outer[2:]
                if outer is not None
                else _outer_tensor_scale(
                    down if down_peak is None else down_peak, "power2"
                )
            )
            if swiglu_pack == "power2_mxfp8":
                product, product_scales, out = _swiglu_down_dual(pre, down, weight_scale)
            else:
                product, out = _swiglu_down(pre, down, weight_scale, swiglu_pack)
        else:
            if swiglu_pack != "epilogue":
                gate, up = pre.float().chunk(2, -1)
                if activation == "situ":
                    product = (
                        (4 * (gate / 4).tanh() * gate.sigmoid())
                        * (25 * (up / 25).tanh())
                    ).bfloat16()
                else:
                    product = (F.silu(gate) * up).bfloat16()
            if down_peak is None and outer is None:
                out = _mm(product, down, True)
            else:
                from ._grouped_lowp import _expert_mm

                factors = torch.cat(
                    (
                        _outer_tensor_scale(
                            maxima if swiglu_pack == "epilogue" else product, "power2"
                        ),
                        outer[2:]
                        if outer is not None
                        else _outer_tensor_scale(down_peak, "power2"),
                    )
                )
                if down_data is None:
                    out = _expert_mm(product, down, factors)
                else:
                    out = _packed_down(product, down, factors, down_data, down_scales)
        out = out.flatten(0, 1)
        if swiglu_pack == "recompute":
            product = None
        extra = () if product_scales is None else (product_scales,)
        ctx.combine_norm = residual is not None
        if ctx.combine_norm:
            from ._rms_residual import _combine_norm

            z, normalized, inv = _combine_norm(out, inverse, weights, residual, norm_gain, ordered_norm)
            ctx.save_for_backward(x, gu, down, ids, weights, inverse, pre, product, out,
                                  *extra, z, norm_gain, inv)
            return z, normalized
        (y,) = _run(shape, cfg, "nvfp4_combine", [*args, out])
        ctx.save_for_backward(x, gu, down, ids, weights, inverse, pre, product, out, *extra)
        # Move the caller’s existing BF16 residual boundary inside autograd.
        return y.bfloat16() if bf16_residual else y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy, dnorm=None):
        x, gu, down, ids, weights, inverse, pre, product, out, *extra = ctx.saved_tensors
        dskip = dgain = None
        if ctx.combine_norm:
            from ._rms_residual import _backward, _grad_rows

            *extra, z, gain, inv = extra
            # Preserve the unrounded FP32 expert gradient at the branch point.
            dskip, partial, dy = _backward(
                z, gain, inv, dnorm.contiguous(), dy.contiguous(), True, _grad_rows(z.size(0)), 4
            )
            dgain = partial.sum(0)
        args = [
            x,
            gu.flatten(0, 1),
            down.flatten(0, 1),
            ids,
            weights,
            inverse,
            dy.contiguous(),
            pre.flatten(0, 1),
            # Slot 9 is unused when the derivative reconstructs the product.
            (pre if product is None else product).flatten(0, 1),
            out,
        ]
        if extra:
            args.append(extra[0].flatten(0, 1))
        dx, dgu, dd, dr = _run(ctx.shape, ctx.cfg, ctx.phase, args)
        return (
            dx,
            dgu.view_as(gu),
            dd.view_as(down),
            None,
            dr,
            *((None,) * 17),
            dskip,
            dgain,
        )


def prepared(
    x,
    gu,
    down,
    route,
    mode="amax",
    activation="silu",
    *,
    peaks=None,
    route_dot=False,
    outer=None,
    swiglu_pack="separate",
    packed_weights=None,
    packed_input=None,
    fast_backward=False,
    bf16_residual=False,
    residual_norm=None,
    ordered_norm=False,
):
    """Trainer-owned peak buffers or FP32 decode factors [X, gate/up, down].

    Refresh after every parameter write. The gated product always uses
    its own current activation maximum. Supplying residual_norm=(skip, gain,
    eps) returns the rounded residual and the next normalized input instead
    of materializing a separate FP32 branch.
    """
    if bf16_residual and not fast_backward:
        raise ValueError("BF16 residual transport requires the specialized backward")
    if fast_backward and (route_dot or x.size(1) > 1024):
        raise ValueError(
            "Specialized backward requires separate route gradients and D <= 1024"
        )
    if packed_input is not None and (
        outer is None
        or mode != "amax"
        or len(packed_input) != 2
        or any(t is None for t in packed_input)
    ):
        raise ValueError(
            "Prepacked token input requires hybrid AMAX and data and scale buffers"
        )
    if packed_weights is not None and (
        outer is None
        or mode != "amax"
        or swiglu_pack != "separate"
        or len(packed_weights) != 4
        or any(t is None for t in packed_weights)
    ):
        raise ValueError(
            "Packed weights require four buffers, hybrid AMAX and separate product packing"
        )
    if swiglu_pack == "recompute":
        if activation != "silu" or down.size(2) != 256:
            raise ValueError("Product recomputation requires H256 SwiGLU")
    elif swiglu_pack == "epilogue":
        if outer is None or mode != "amax" or activation not in ("silu", "situ"):
            raise ValueError("Gate epilogue requires hybrid AMAX and SwiGLU or SiTU")
    elif swiglu_pack != "separate" and (
        swiglu_pack not in ("power2", "exact", "power2_mxfp8")
        or activation != "silu"
        or down.size(2) != 256
    ):
        raise ValueError(
            "Fused packing requires H256 SwiGLU and power2 or exact row scales"
        )
    if outer is not None and (
        peaks is not None
        or outer.shape != (3,)
        or outer.device != x.device
        or outer.dtype != torch.float32
        or outer.requires_grad
        or not outer.is_contiguous()
    ):
        raise ValueError(
            "Expected three contiguous FP32 outer scales without peak buffers"
        )
    if (peaks is not None or outer is not None) and mode == "dense":
        raise ValueError("Weight peaks require a packed gate")
    e, c = route.expert_ids.shape
    if (
        not x.is_cuda
        or x.shape[1] % 128
        or down.size(2) % 128
        or e > 65535
        or (c + 127) // 128 * 4 > 65535
    ):
        raise ValueError(
            "NVFP4 experts need CUDA, aligned widths and legal expert and capacity grids"
        )
    if residual_norm is not None and (
        bf16_residual or c % 128 or x.size(1) != 768 or route.inverse.size(1) != 4
        or x.size(0) % 16 or residual_norm[0].shape != x.shape or residual_norm[2] != 1e-5
    ):
        raise ValueError("Combine and RMSNorm requires aligned D768 top-4 and eps=1e-5")
    return _Prepared.apply(
        x,
        gu,
        down,
        route.expert_ids,
        route.route_weights,
        route.inverse,
        mode,
        activation,
        None if peaks is None else peaks[0],
        None if peaks is None else peaks[1],
        route_dot,
        outer,
        swiglu_pack,
        *(packed_weights if packed_weights is not None else (None,) * 4),
        *(packed_input if packed_input is not None else (None, None)),
        fast_backward,
        bf16_residual,
        ordered_norm,
        residual_norm[0] if residual_norm is not None else None,
        residual_norm[1] if residual_norm is not None else None,
    )


@torch.library.custom_op("rtx::nvfp4_expert_gate", mutates_args=(), device_types="cuda")
def _gate(
    x: torch.Tensor,
    w: torch.Tensor,
    ids: torch.Tensor,
    inverse: torch.Tensor,
    factors: torch.Tensor,
    policy: str,
    packed: torch.Tensor | None = None,
    scales: torch.Tensor | None = None,
    token: torch.Tensor | None = None,
    st: torch.Tensor | None = None,
) -> torch.Tensor:
    return _gate_impl(x, w, ids, inverse, factors, policy, packed, scales, token, st)


@torch.library.custom_op(
    "rtx::nvfp4_expert_gate_glu", mutates_args=(), device_types="cuda"
)
def _gate_glu(
    x: torch.Tensor,
    w: torch.Tensor,
    ids: torch.Tensor,
    inverse: torch.Tensor,
    factors: torch.Tensor,
    activation: str,
    token: torch.Tensor | None = None,
    st: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if activation not in ("silu", "situ"):
        raise ValueError("Expected SwiGLU or SiTU")
    return _gate_impl(
        x, w, ids, inverse, factors, "amax", None, None, token, st, activation
    )


@_gate_glu.register_fake
def _fake_gate_glu(x, w, ids, inverse, factors, activation, token=None, st=None):
    pre = _fake_gate(x, w, ids, inverse, factors, "amax")
    maxima = factors.new_empty((pre.numel() // 4096,))
    return pre, pre.new_empty((*pre.shape[:2], w.size(1) // 2)), maxima


def _gate_impl(
    x,
    w,
    ids,
    inverse,
    factors,
    policy,
    packed,
    scales,
    token,
    st,
    activation=None,
    product_scale=None,
):
    from .configs.nvfp4 import NVFP4Problem, NVFP4QuantConfig
    from .configs.pingpong import pingpong_config
    from .fp4 import _empty_nvfp4_scales, _packed_fp4_view
    from .kernels.mxfp8_saved import launch
    from .kernels.nvfp4_gemm import compile_nvfp4_grouped_gemm
    from .kernels.nvfp4_moe import Gather
    from .kernels.nvfp4_quant import compile_nvfp4_quant
    from .runtime import validate_runtime_environment

    validate_runtime_environment()
    n, d = x.shape
    e, c = ids.shape
    m = (c + 127) // 128 * 128
    width = w.size(1)
    if (
        min(n, d, e, c, width) < 1
        or w.shape != (e, width, d)
        or d % 128
        or width % 128
        or inverse.ndim != 2
        or inverse.size(0) != n
        or not 1 <= inverse.size(1) <= e
        or factors.shape != (2,)
        or policy not in ("amax", "four_over_six")
        or max(e * m * max(width, d), w.numel(), x.numel(), inverse.numel()) >= 2**31
        or torch.cuda.get_device_capability(x.device) != (12, 0)
        or any(
            t.dtype != dt or (not t.is_contiguous() and not (t is w and packed is not None)) or x.device != t.device
            for t, dt in (
                (x, torch.bfloat16),
                (w, torch.bfloat16),
                (ids, torch.int64),
                (inverse, torch.int64),
                (factors, torch.float32),
            )
        )
    ):
        raise ValueError("Invalid grouped FP4 gate operands")
    with torch.cuda.device(x.device):
        cfg = NVFP4QuantConfig(
            scale_layout="mma128",
            values_per_lane=8,
            load_bits=128,
            packed_store_bits=32,
            block_scale_selection=policy,
            adaptive_reuse_packed=policy != "amax",
        )
        plain = replace(cfg, scale_layout="row_major")
        ax = x.new_empty((e * m, d // 2), dtype=torch.uint8)
        sx = _empty_nvfp4_scales(e * m, d, cfg, x.device)
        if token is None and st is None:
            token = x.new_empty((n, d // 2), dtype=torch.uint8)
            st = _empty_nvfp4_scales(n, d, plain, x.device)
            compile_nvfp4_quant(n, d, plain)(
                x if x.data_ptr() % 16 == 0 else x.clone(), token, st, factors[:1]
            )
        elif (
            policy != "amax"
            or token is None
            or st is None
            or token.shape != (n, d // 2)
            or st.shape != (n, d // 16)
            or token.data_ptr() % 8
            or token.dtype != torch.uint8
            or st.dtype != torch.float8_e4m3fn
            or any(
                t.device != x.device or not t.is_contiguous() or t.requires_grad
                for t in (token, st)
            )
        ):
            raise ValueError("Expected contiguous NVFP4 token operands")
        launch(Gather(n, c, e, inverse.size(1)), m, d, token, st, ids, inverse, ax, sx)
        if packed is None and scales is None:
            aw = w.new_empty((e * width, d // 2), dtype=torch.uint8)
            sw = _empty_nvfp4_scales(e * width, d, cfg, x.device)
            wf = w.view(-1, d)
            if activation is not None:
                from .kernels.nvfp4_quant import compile_nvfp4_gate_quant

                quant = compile_nvfp4_gate_quant(e * width, d, cfg, width)
            else:
                quant = compile_nvfp4_quant(e * width, d, cfg)
            quant(wf if wf.data_ptr() % 16 == 0 else wf.clone(), aw, sw, factors[1:])
        else:
            aw, sw = _checked_weights(w, packed, scales)
        out = x.new_empty((e * m, width))
        gemm = pingpong_config(fp4=True, tile_k=256 if d % 256 == 0 else 128)
        if activation is not None:
            product = x.new_empty((e * m, width // 2))
            if product_scale is not None:
                # Frozen-block diagnostic only. This factor must be known
                # before any CTA can emit the final E2M1 product.
                if (
                    width % 256
                    or product_scale.shape != (1,)
                    or product_scale.dtype != torch.float32
                    or product_scale.device != x.device
                ):
                    raise ValueError(
                        "Expected aligned hidden width and scalar product scale"
                    )
                codes = x.new_empty((e * m, width // 4), dtype=torch.uint8)
                blocks = _empty_nvfp4_scales(e * m, width // 2, cfg, x.device)
                compile_nvfp4_grouped_gemm(
                    NVFP4Problem(m, width, d),
                    gemm,
                    experts=e,
                    outer_factor_mode="pair",
                    gate_activation=activation,
                    pack_product=True,
                )(
                    _packed_fp4_view(ax),
                    _packed_fp4_view(aw),
                    sx,
                    sw,
                    product,
                    (factors, out, product_scale, codes, blocks),
                )
                return (
                    out.view(e, m, width),
                    product.view(e, m, width // 2),
                    codes,
                    blocks,
                )
            maxima = factors.new_empty((out.numel() // 4096,))
            compile_nvfp4_grouped_gemm(
                NVFP4Problem(m, width, d),
                gemm,
                experts=e,
                outer_factor_mode="pair",
                gate_activation=activation,
            )(
                _packed_fp4_view(ax),
                _packed_fp4_view(aw),
                sx,
                sw,
                product,
                (factors, out, maxima),
            )
            return out.view(e, m, width), product.view(e, m, width // 2), maxima
        compile_nvfp4_grouped_gemm(
            NVFP4Problem(m, width, d), gemm, experts=e, outer_factor_mode="pair"
        )(_packed_fp4_view(ax), _packed_fp4_view(aw), sx, sw, out, factors)
        return out.view(e, m, width)


@_gate.register_fake
def _fake_gate(
    x, w, ids, inverse, factors, policy, packed=None, scales=None, token=None, st=None
):
    return x.new_empty((ids.size(0), (ids.size(1) + 127) // 128 * 128, w.size(1)))


def _pack_swiglu(pre, weight_scale, mode, *, dual=False):
    from .fp4 import _empty_nvfp4_scales
    from .kernels.mxfp8_saved import launch
    from .kernels.nvfp4_swiglu import PackSwiGLU, PackSwiGLUDual

    e, m, _ = pre.shape
    op = PackSwiGLUDual(mode, slots=m) if dual else PackSwiGLU(mode)
    packed = pre.new_empty((e * m, 128), dtype=torch.uint8)
    scales = _empty_nvfp4_scales(e * m, 256, op.config, pre.device)
    factors = weight_scale.new_empty(e * m)
    if dual:
        pt = pre.new_empty((e, 256, m), dtype=torch.float8_e4m3fn)
        spt = pre.new_empty((e, 256, m // 32), dtype=torch.uint8)
        launch(op, e * m, 256, pre, weight_scale, packed, scales, factors, pt, spt)
        return (pt, spt), packed, scales, factors
    product = pre.new_empty((e, m, 256))
    launch(op, e * m, 256, pre, weight_scale, product, packed, scales, factors)
    return product, packed, scales, factors


@torch.library.custom_op("rtx::nvfp4_swiglu_down", mutates_args=(), device_types="cuda")
def _swiglu_down(
    pre: torch.Tensor, down: torch.Tensor, weight_scale: torch.Tensor, mode: str
) -> tuple[torch.Tensor, torch.Tensor]:
    return _swiglu_down_impl(pre, down, weight_scale, mode)


@torch.library.custom_op("rtx::nvfp4_swiglu_down_dual", mutates_args=(), device_types="cuda")
def _swiglu_down_dual(
    pre: torch.Tensor, down: torch.Tensor, weight_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    (pt, spt), out = _swiglu_down_impl(pre, down, weight_scale, "power2", dual=True)
    return pt, spt, out


@_swiglu_down_dual.register_fake
def _fake_swiglu_down_dual(pre, down, weight_scale):
    e, m, _ = pre.shape
    return (
        pre.new_empty((e, 256, m), dtype=torch.float8_e4m3fn),
        pre.new_empty((e, 256, m // 32), dtype=torch.uint8),
        pre.new_empty((e, m, down.size(1))),
    )


def _swiglu_down_impl(pre, down, weight_scale, mode, *, dual=False):
    from .configs.nvfp4 import NVFP4Problem
    from .configs.pingpong import pingpong_config
    from .fp4 import _empty_nvfp4_scales, _packed_fp4_view
    from .kernels.nvfp4_gemm import compile_nvfp4_grouped_gemm
    from .kernels.nvfp4_quant import compile_nvfp4_quant
    from .kernels.nvfp4_swiglu import PackSwiGLU

    e, m, width = pre.shape
    d = down.size(1)
    if (
        mode not in ("power2", "exact")
        or width != 512
        or down.shape != (e, d, 256)
        or min(e, m, d) < 1
        or m % 128
        or d % 128
        or weight_scale.shape != (1,)
        or max(pre.numel(), down.numel(), e * m * d) >= 2**31
        or torch.cuda.get_device_capability(pre.device) != (12, 0)
        or any(
            t.device != pre.device or t.dtype != dtype or not t.is_contiguous()
            for t, dtype in (
                (pre, torch.bfloat16),
                (down, torch.bfloat16),
                (weight_scale, torch.float32),
            )
        )
    ):
        raise ValueError(
            "Expected aligned SM120 H256 SwiGLU operands and one FP32 weight scale"
        )
    with torch.cuda.device(pre.device):
        product, ax, sx, factors = _pack_swiglu(
            pre if pre.data_ptr() % 16 == 0 else pre.clone(), weight_scale, mode, dual=dual
        )
        # Down weights have no partial rows. Give each thread its own
        # 16-value scale block and use the same schedule for both saved states.
        cfg = replace(PackSwiGLU.config, values_per_lane=16, num_warps=16, persistent_waves=6)
        aw = down.new_empty((e * d, 128), dtype=torch.uint8)
        sw = _empty_nvfp4_scales(e * d, 256, cfg, down.device)
        w = down.view(-1, 256)
        compile_nvfp4_quant(e * d, 256, cfg)(
            w if w.data_ptr() % 16 == 0 else w.clone(), aw, sw, weight_scale
        )
        out = down.new_empty((e * m, d))
        compile_nvfp4_grouped_gemm(
            NVFP4Problem(m, d, 256),
            pingpong_config(fp4=True, tile_k=256),
            experts=e,
            outer_factor_mode="expert_row",
        )(_packed_fp4_view(ax), _packed_fp4_view(aw), sx, sw, out, factors)
        return product, out.view(e, m, d)


@_swiglu_down.register_fake
def _fake_swiglu_down(pre, down, weight_scale, mode):
    return pre.new_empty((*pre.shape[:2], 256)), pre.new_empty(
        (*pre.shape[:2], down.size(1))
    )


def _checked_weights(weight, packed, scales):
    e, n, k = weight.shape
    for t, dtype, shape in (
        (packed, torch.uint8, (e * n, k // 2)),
        (scales, torch.float8_e4m3fn, (e * n // 128, k // 128, 1024)),
    ):
        if (
            t is None
            or t.device != weight.device
            or t.dtype != dtype
            or t.shape != shape
            or not t.is_contiguous()
            or t.requires_grad
            or t.data_ptr() % 16
        ):
            raise ValueError(
                "Expected an aligned packed expert weight and MMA128 scales"
            )
    return packed, scales


@torch.library.custom_op("rtx::nvfp4_packed_down", mutates_args=(), device_types="cuda")
def _packed_down(
    product: torch.Tensor,
    down: torch.Tensor,
    factors: torch.Tensor,
    packed: torch.Tensor,
    scales: torch.Tensor,
) -> torch.Tensor:
    from ._grouped_lowp import _validate
    from .configs.nvfp4 import NVFP4Problem, NVFP4QuantConfig
    from .configs.pingpong import pingpong_config
    from .fp4 import _empty_nvfp4_scales, _packed_fp4_view
    from .kernels.nvfp4_gemm import compile_nvfp4_grouped_gemm
    from .kernels.nvfp4_quant import compile_nvfp4_quant
    from .runtime import validate_runtime_environment

    validate_runtime_environment()
    _validate(product, down)
    _checked_weights(down, packed, scales)
    if (
        factors.shape != (2,)
        or factors.dtype != torch.float32
        or factors.device != down.device
        or not factors.is_contiguous()
        or torch.cuda.get_device_capability(down.device) != (12, 0)
    ):
        raise ValueError("Expected SM120 and two contiguous FP32 factors")
    e, m, k = product.shape
    n = down.size(1)
    with torch.cuda.device(product.device):
        q = NVFP4QuantConfig(
            scale_layout="mma128",
            values_per_lane=8,
            load_bits=128,
            packed_store_bits=32,
        )
        ax = product.new_empty((e * m, k // 2), dtype=torch.uint8)
        sx = _empty_nvfp4_scales(e * m, k, q, product.device)
        x = product.view(-1, k)
        compile_nvfp4_quant(e * m, k, q)(
            x if x.data_ptr() % 16 == 0 else x.clone(), ax, sx, factors[:1]
        )
        out = product.new_empty((e * m, n))
        cfg = pingpong_config(fp4=True, tile_k=256 if k % 256 == 0 else 128)
        compile_nvfp4_grouped_gemm(
            NVFP4Problem(m, n, k), cfg, experts=e, outer_factor_mode="pair"
        )(_packed_fp4_view(ax), _packed_fp4_view(packed), sx, scales, out, factors)
        return out.view(e, m, n)


@_packed_down.register_fake
def _fake_packed_down(product, down, factors, packed, scales):
    return product.new_empty((*product.shape[:2], down.size(1)))


@torch.library.custom_op("rtx::nvfp4_rms_pack", mutates_args=(), device_types="cuda")
def _rms_pack(
    x: torch.Tensor, gamma: torch.Tensor, outer: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from .runtime import load_kernel_symbol

    op = load_kernel_symbol("nvfp4_rms", "RMSPack")
    from .kernels.mxfp8_saved import launch

    n, d = x.shape
    if (
        d != 768
        or n < 1
        or n * d >= 2**31
        or gamma.shape != (d,)
        or outer.shape != (1,)
        or outer.requires_grad
        or not eps > 0
        or torch.cuda.get_device_capability(x.device) != (12, 0)
        or any(
            t.device != x.device or t.dtype != dt or not t.is_contiguous()
            for t, dt in (
                (x, torch.bfloat16),
                (gamma, torch.float32),
                (outer, torch.float32),
            )
        )
    ):
        raise ValueError("Invalid SM120 NVFP4 RMSNorm operands")
    z, q, s, inv = _rms_buffers(x)
    launch(
        op(d, eps),
        n,
        d,
        x if x.data_ptr() % 8 == 0 else x.clone(),
        gamma if gamma.data_ptr() % 16 == 0 else gamma.clone(),
        outer,
        z,
        q,
        s,
        inv,
    )
    return z, q, s, inv


def _rms_buffers(x):
    n, d = x.shape
    return (
        torch.empty_like(x),
        x.new_empty((n, d // 2), dtype=torch.uint8),
        x.new_empty((n, d // 16), dtype=torch.float8_e4m3fn),
        x.new_empty((n, 1), dtype=torch.float32),
    )


@_rms_pack.register_fake
def _fake_rms(x, gamma, outer, eps):
    return _rms_buffers(x)


def _save_rms(ctx, inputs, output):
    x, w, _, _ = inputs
    _, q, s, inv = output
    ctx.mark_non_differentiable(q, s, inv)
    ctx.save_for_backward(x, w, inv)


def _backward_rms(ctx, dz, *_):
    x, w, inv = ctx.saved_tensors
    dx, dw = torch.ops.aten._fused_rms_norm_backward(
        dz.float(), x.float(), [x.size(1)], inv, w, [True, True]
    )
    return dx.bfloat16(), dw, None, None


_rms_pack.register_autograd(_backward_rms, setup_context=_save_rms)
