"""Weight-only preparation for routed expert training and dense SiTU."""

from dataclasses import replace

import torch

from .._frozen_situ import _run
from ..experimental_situ_step import _pack
from ..moe import DEFAULT_MOE_CONFIG, _config_key


def mx_config():
    from ..autotune.pingpong import experts

    c = DEFAULT_MOE_CONFIG
    return experts(
        replace(
            c,
            training_state="gate_up_bf16",
            save_expert_output=True,
            combine_reduce_engine="token",
            dx_reduce_engine="token",
            fuse_saved_route=True,
            prepared=replace(c.prepared, input_preparation="quantize_once", capacity_multiple=128),
        )
    )


class _MX(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gu, down, ids, v, inv, key, g, sg, w, sw, wt, swt, gt, sgt):
        ctx.shape = (x.shape[0], x.shape[1], gu.size(0), ids.size(1), inv.size(1), down.size(2))
        ctx.key = key
        y, q, s, pre, out = _run(ctx.shape, key, "reuse_product_forward", [x, g, w, ids, v, inv, sg, sw])
        ctx.save_for_backward(x, wt, gt, ids, v, inv, q, s, pre, out, swt, sgt)
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, wt, gt, ids, v, inv, *saved = ctx.saved_tensors
        dx, dg, dw, dv = _run(
            ctx.shape,
            ctx.key,
            "reuse_product_backward",
            [x, wt, gt, ids, v, inv, dy.contiguous(), *saved],
        )
        _, d, e, _, _, h = ctx.shape
        return (dx, dg.view(e, 2 * h, d), dw.view(e, d, h), None, dv, None, None) + (None,) * 8


class _Hybrid(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gu, down, ids, v, inv, cfg, policy, outer, g, sg, gt, sgt, w, sw, wt, swt):
        from .. import _nvfp4_moe as nv
        from .._nvfp4_expert_dual import dual_pack, packed_down
        from ..fp4 import _outer_tensor_scale

        e, c = ids.shape
        n, d = x.shape
        h = down.shape[2]
        ctx.shape = shape = (n, d, e, c, inv.shape[1], h)
        ctx.cfg = cfg
        f = torch.cat((_outer_tensor_scale(x, "power2"), outer[:1]))
        pre = nv._gate(x, gu, ids, inv, f, policy, g, sg)
        gate, up = pre.float().chunk(2, -1)
        product = (torch.nn.functional.silu(gate) * up).bfloat16()
        f = torch.cat((_outer_tensor_scale(product, "power2"), outer[1:]))
        p, s, ht, sht = dual_pack(product, f[:1])
        out = packed_down(p, s, w, sw, f, e)
        (y,) = nv._run(shape, cfg, "nvfp4_combine", [x, gt, wt, ids, v, inv, out])
        ctx.save_for_backward(x, ids, v, inv, pre, out, wt, swt, gt, sgt, ht, sht)
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        from .. import _nvfp4_moe as nv

        x, ids, v, inv, pre, out, wt, swt, gt, sgt, ht, sht = ctx.saved_tensors
        _, d, e, _, _, h = ctx.shape
        args = [
            x,
            gt,
            wt,
            ids,
            v,
            inv,
            dy.contiguous(),
            pre.flatten(0, 1),
            ht,
            out,
            sht,
            wt,
            swt,
            gt,
            sgt,
        ]
        if nv._panel_schedule(*ctx.shape):
            args[8] = args[7]
            args[10:] = [wt, swt, gt, sgt, ht, sht]
            phase = "nvfp4_backward_panels_saved_product"
        else:
            phase = "nvfp4_backward_dual_published"
        dx, dg, dd, dr = nv._run(ctx.shape, ctx.cfg, phase, args)
        return (dx, dg.view(e, 2 * h, d), dd.view(e, d, h), None, dr, None) + (None,) * 11


class Pair:
    """Two linked banks with shared scheduling and independent gradient leaves."""

    save_tokens = False

    norm = None

    def __init__(self, gu, down, kind, rotation=16):
        from ..experimental_situ_moe import SiTUExpertSchedule

        self.kind, self.edges, self.rotation = kind, (gu, down), rotation
        self.plan = SiTUExpertSchedule(
            adjoint="paired_wide",
            dx_panel=128,
            down_panel=128,
            scatter_input=True,
            weights_first=True,
            packed_gather=True,
        )
        self.policy = "amax"
        self.square = down.size(-1) == 128
        self.fixed = False
        self.route_gradient = "hidden"
        if kind == "mx_experts":
            self.key = _config_key(mx_config())

    def configure(self, module):
        from ..experimental_situ_moe import SiTUExpertSchedule

        self.rotation = module.situ_rotation_size
        self.route_gradient = module.situ_route_gradient
        self.fixed = module.situ_fixed_weight_scale
        self.square = module.situ_square_weights
        if not self.square:
            self.plan = SiTUExpertSchedule(dx_panel=128)

    def delayed_plan(self):
        if self.edges[1].size(-1) == 256 and not self.square and self.route_gradient == "hidden":
            return replace(
                self.plan,
                adjoint="strips_wide",
                scatter_input=True,
                weights_first=True,
                down_panel=128,
                packed_gather=True,
                down_peaks=True,
            )
        if self.square:
            return self.plan
        raise ValueError("Expected H128 square layout or H256 hidden route gradients")

    def publish(self, gu, down):
        """Reuse resident banks, including exact scale codes and both axes."""
        if down.ndim != 3:
            return False
        e, d, h = down.shape
        if self.kind == "mx_experts":
            from .._moe_execution import execute, layout

            key, _, _, views, outputs = layout((128, d, e, 128, 1, h), self.key, "situ_train_pack")
            if len(outputs) != len(views):
                return False
            buffers = [None] * len(views)
            for idx, value in zip(outputs, self.data, strict=True):
                buffers[idx] = value
            execute([gu.flatten(0, 1), down.flatten(0, 1)], buffers, key)
        elif self.kind == "hybrid_experts" and self.policy == "amax":
            from .._nvfp4_expert_dual import scales
            from ..runtime import load_kernel_symbol

            pack = load_kernel_symbol("nvfp4_expert_dual", "pack")
            f = self.data[0]
            f.copy_(scales(gu, down))
            pack(gu, f[:1], self.data[1:5])
            pack(down, f[1:], self.data[5:])
        elif self.kind == "eden_experts" and self.square and not self.fixed:
            from ..experimental_situ_step import _weight_factors
            from ..kernels.mxfp8_saved import launch
            from ..kernels.situ_square_weights import SquareWeights

            f = self.data[0]
            f.copy_(_weight_factors(gu, down))
            native = self.plan.plan(rotation_size=16, square_weights=True).adjoint_path in (
                "strips",
                "strips_wide",
            )
            launch(
                SquareWeights(2 * h, d, True, True, self.plan.dx_panel),
                e * 2 * h,
                d,
                gu,
                f[:1],
                *self.data[1:5],
            )
            launch(
                SquareWeights(d, h, False, native, self.plan.down_panel),
                e * d,
                h,
                down,
                f[1:],
                *self.data[5:],
            )
        else:
            return False
        torch.autograd.graph.increment_version(self.data)
        return True

    def pack(self, gu, down):
        if self.kind == "mx_experts":
            e, d, h = down.shape
            return _run(
                (128, d, e, 128, 1, h),
                self.key,
                "situ_train_pack",
                [gu.flatten(0, 1), down.flatten(0, 1)],
            )
        if self.kind == "hybrid_experts":
            from .._nvfp4_expert_dual import dual_pack, scales

            f = scales(gu, down)
            data = dual_pack(gu, f[:1])
            if self.policy == "four_over_six":
                from ..configs.nvfp4 import NVFP4QuantConfig
                from ..kernels.nvfp4_quant import compile_nvfp4_quant

                c = NVFP4QuantConfig(
                    scale_layout="mma128",
                    values_per_lane=8,
                    load_bits=128,
                    packed_store_bits=32,
                    block_scale_selection=self.policy,
                    adaptive_reuse_packed=True,
                )
                flat = gu.flatten(0, 1)
                compile_nvfp4_quant(*flat.shape, c)(flat, *data[:2], f[:1])
            return (f, *data, *dual_pack(down, f[1:]))
        if self.kind == "eden_experts":
            if self.square and not self.fixed:
                return _pack(gu, down, self.plan)
            from ..experimental_situ_eden import _peaks, _prepare

            e, d, h = down.shape
            g, w = gu.flatten(0, 1), down.flatten(0, 1)
            _, ones, f = _peaks(gu.new_zeros((128, d)), g, w, 0.5, True, e, self.fixed)
            if self.fixed:
                from ..experimental_situ_step import _pack_nv

                return _pack_nv(g, w, e, self.plan, torch.stack((f[1], f[3])))
            return (
                torch.stack((f[1], f[3])),
                *_prepare(g, [f[1:2], ones[: e * 2 * h]], "linear_gu_row", experts=e),
                *_prepare(w, [f[3:], ones[e * 2 * h :]], "linear_down_row"),
            )
        from .._frozen_situ import FrozenShared

        packed = FrozenShared(gu, down)
        return (packed.outer, packed.g, packed.sg, packed.b, packed.sb)

    def dense(self, x, plan):
        plan = self.search.select(self, x, plan, self._dense)
        return self._dense(x, plan, None)

    def _dense(self, x, plan, route, *, prepared=None):
        from .._frozen_situ import _input_factors
        from ..experimental_situ_eden import _DENSE_FIELDS, _DenseRotationPlan, _SiTU
        from ..experimental_situ_moe import _pad
        from ._shared_row import RowPlan, RowSiTU

        gu, w = self.edges
        if isinstance(plan, RowPlan):
            if prepared is not None:
                raise ValueError("Row equalization needs a separate shared input")
            a = x.reshape(-1, gu.shape[1]).contiguous()
            out = RowSiTU.apply(_pad(a), gu, w, plan, *self.data)
            return out[: a.size(0)].view_as(x)
        if not plan.linear_pack or plan.gate_path == "standard":
            raise ValueError("Prepared SiTU needs a native linear gate")
        if self.rotation == 16:
            plan = _DenseRotationPlan(**{k: getattr(plan, k) for k in _DENSE_FIELDS})
        elif getattr(plan, "prepare_dw", False) and not torch.is_grad_enabled():
            # Function.forward runs with grad disabled even while training.
            # Decide before apply so inference never draws signs or prepares dW.
            plan = replace(plan, prepare_dw=False)
        a = x.reshape(-1, gu.shape[1]).contiguous()
        flat = _pad(a)
        outer, *weights = self.data
        if prepared is None:
            r, f = _input_factors(flat.detach(), outer, torch.compiler.is_compiling())
            prepared = (r, f, *weights)
        out = _SiTU.apply(
            flat, gu, w, 0.5, plan, False, None, None, None, None, "output", 0, False, None, None, *prepared
        )
        return out[: a.shape[0]].view(*x.shape[:-1], w.shape[0])

    def routed(self, x, route):
        from .._nvfp4_moe import _config

        seed = (
            self.plan
            if self.kind == "eden_experts"
            else self.key
            if self.kind == "mx_experts"
            else _config(route[2].size(1))
        )
        plan = self.search.select(self, x, seed, self._routed, route)
        return self._routed(x, plan, route)

    def _routed(self, x, plan, route, *, prepared=None):
        from ..experimental_situ_moe import _routed
        from ..moe import _validate

        gu, w = self.edges
        if self.kind == "eden_experts":
            if plan.scatter_input and (
                len(route) != 3
                or x.size(0) % 128
                or x.size(1) % 256
                or route[2].size(1) > 8
                or route[0].size(1) % 128
                or route[0].numel() != route[2].numel()
            ):
                # A padded or partial bank cannot scatter directly. Clear
                # its dependent schedules as a unit, including cached plans.
                plan = replace(
                    plan, scatter_input=False, weights_first=False, grouped_scales=False,
                    joint_scatter=False, overlap_scan="", scatter_dy=False,
                    dy_tile="32x16" if plan.dy_tile == "64x64x128_parallel" else plan.dy_tile,
                )
            return _routed(
                x,
                gu,
                w,
                route,
                schedule=plan,
                save_tokens=self.save_tokens,
                route_gradient=self.route_gradient,
                rotation_size=self.rotation,
                square_weights=self.square,
                graph_cast=torch.compiler.is_compiling(),
                weight_pack=self.data if prepared is None else prepared,
                norm_leaves=self.norm.select(route[0], plan) if self.norm else (None, None),
            )
        _validate(x, gu, w, *route[:3], variable_routes=len(route) == 4, prepared=True)
        if self.kind == "mx_experts":
            return _MX.apply(x, gu, w, *route[:3], plan, *self.data)
        return _Hybrid.apply(x, gu, w, *route[:3], plan, self.policy, *self.data)
