"""Forward-only SiTU operands. Packed rows are independent of route capacity."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from ._short_bank import (
    MAX_DIRECT_ROWS,
    MAX_SHORT_SLOTS,
    SHORT_GATES,
    short_bank,
    short_input,
)
from .experimental_situ_eden import (
    _aligned,
    _alloc,
    _check_buffers,
    _peaks,
    _prepare,
    _product,
)
from .experimental_situ_moe import (
    _gather,
    _pad,
    _panel_project,
    _reduce,
    _scatter,
)
from .fp4 import _check_sm12x


@torch.library.custom_op(
    "rtx_experimental::frozen_situ_peaks", mutates_args=(), device_types="cuda"
)
def _input_factors(x: Tensor, outer: Tensor, compiled: bool) -> tuple[Tensor, Tensor]:
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_eden_peaks import PairedInputPeaks, Peaks

    m, d = x.shape
    _aligned(m, d)
    _check_buffers(
        x.device, [x, outer], [(x.shape, torch.bfloat16), ((2,), torch.float32)]
    )
    r, f = _input_factors_fake(x, outer, compiled)
    # The empty weight grid never addresses either placeholder. Use the
    # original eager/compiled division semantics for the input equalizer.
    paired = m >= 8192 and d == 1024 and x.data_ptr() % 16 == 0
    op = (PairedInputPeaks if paired else Peaks)(
        d,
        128,
        d,
        0.5,
        compiled,
        x.data_ptr() % 16 == 0,
        fixed_weight_scale=True,
        frozen=True,
    )
    if paired:
        launch(op, m, d, x, r, outer, r.new_empty(m // 2), f)
    else:
        launch(op, m, d, x, x, x, r, outer, torch.empty_like(r), f)
    return r, f


@_input_factors.register_fake
def _input_factors_fake(x, outer, compiled):
    return outer.new_empty(x.shape[0]), outer.new_empty(4)


def _validate_weights(gu, w):
    if gu.ndim != 3 or w.ndim != 3:
        raise ValueError("Expected expert matrices")
    e, d, h = w.shape
    if e < 1 or e > 65535 or gu.shape != (e, 2 * h, d) or h not in (128, 256):
        raise ValueError("Expected H128 or H256 gate/up and down weights")
    _aligned(e * d, h)
    _aligned(e * 2 * h, d)
    _aligned(d, h)
    _check_sm12x(gu.device)
    _check_buffers(
        gu.device, [gu, w], [(gu.shape, torch.bfloat16), (w.shape, torch.bfloat16)]
    )


def _check_inputs(x, ids, v, inv, e, d, device, h):
    n = x.shape[0]
    if ids.ndim != 2 or inv.ndim != 2 or x.ndim != 2:
        raise ValueError("Expected flat tokens and static routing matrices")
    c, k = ids.shape[1], inv.shape[1]
    if (
        min(n, c, k) < 1
        or k > e
        or n * k > e * c
        or x.device != device
        or max(n * d, e * ((c + 127) // 128 * 128) * max(d, 2 * h)) >= 2**31
    ):
        raise ValueError("Invalid frozen expert geometry or device")
    _check_buffers(
        device,
        [x, ids, v, inv],
        [
            ((n, d), torch.bfloat16),
            ((e, c), torch.int64),
            ((e, c), torch.float32),
            ((n, k), torch.int64),
        ],
    )


@dataclass(frozen=True)
class ForwardPlan:
    gate: str = "tma"
    scatter: bool = False
    panel: int = 0
    grouped_scales: bool = False


def _forward_weights(x, outer, experts, gate, panel):
    """Prepack validated H128 matrices during snapshot construction."""
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_square_weights import ForwardSquareWeights

    if x.data_ptr() % 16:
        x = x.clone()
    m, k = x.shape
    op = ForwardSquareWeights(m // experts, k, gate, True, panel)
    packed = _alloc(x, m, k)
    launch(op, m, k, x, outer, *packed)
    return packed


class FrozenNV(nn.Module):
    """Packed H128 square or H128/H256 row weights with the source factors."""

    @torch.no_grad()
    def __init__(
        self, gu, w, *, panel=0, square_weights=True, fixed_weight_scale=False
    ):
        super().__init__()
        _validate_weights(gu, w)
        e, d, h = w.shape
        if type(square_weights) is not bool or (square_weights and h != 128):
            raise ValueError("Square weights require H128")
        if panel and not square_weights:
            raise ValueError("Panels require square weights")
        if type(fixed_weight_scale) is not bool or (
            fixed_weight_scale and not square_weights
        ):
            raise ValueError("Fixed weight factors require square weights")
        self.fixed_weight_scale = fixed_weight_scale
        self.e, self.d, self.h = e, d, h
        self.square_weights = square_weights
        if type(panel) is not int or panel < 0 or panel % 128 or (panel and d % panel):
            raise ValueError("Invalid frozen panel width")
        self.panel = panel
        gu, w = gu.flatten(0, 1), w.flatten(0, 1)
        dummy = gu.new_zeros((128, d))
        _, ones, f = _peaks(dummy, gu, w, 0.5, False, e, fixed_weight_scale)
        self.register_buffer("outer", torch.stack((f[1], f[3])))
        if square_weights:
            g, sg = _forward_weights(gu, f[1:2], e, True, 0)
            b, sb = _forward_weights(w, f[3:], e, False, panel)
        else:
            rg, rd = ones.split((gu.shape[0], w.shape[0]))
            g, sg = _prepare(gu, [f[1:2], rg], "linear_gu_row", experts=e)
            b, sb = _prepare(w, [f[3:], rd], "linear_down_row")
        for name, t in (("g", g), ("sg", sg), ("b", b), ("sb", sb)):
            self.register_buffer(name, t)
        self.eval()

    def forward(self, x, ids, v, inv, plan=ForwardPlan()):
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("Frozen SiTU requires inference")
        _check_inputs(x, ids, v, inv, self.e, self.d, self.outer.device, self.h)
        if plan.gate.startswith("inline_"):
            from ._inline_situ import inline_bank

            if (
                not self.square_weights
                or self.h != 128
                or self.panel
                or plan.panel
                or plan.scatter
                or plan.grouped_scales
            ):
                raise ValueError("Inline gates require native square H128 weights")
            return inline_bank(
                x,
                ids,
                v,
                inv,
                self.g,
                self.sg,
                self.b,
                self.sb,
                self.outer,
                plan.gate,
                torch.compiler.is_compiling(),
            )
        if (
            plan.gate not in ("tma", "pingpong", "register", *SHORT_GATES)
            or plan.panel != self.panel
        ):
            raise ValueError("Invalid frozen SiTU plan")
        if plan.grouped_scales and not plan.scatter:
            raise ValueError("Grouped scales require scatter")
        if plan.gate == "short_direct":
            q, s, r, factors = short_input(
                x, [self.outer], torch.compiler.is_compiling()
            )
            return self._short(q, s, r, factors[0], ids, v, inv, plan)
        n = x.shape[0]
        x = _pad(x)
        r, f = _input_factors(x, self.outer, torch.compiler.is_compiling())
        if plan.gate in SHORT_GATES:
            q, s = _prepare(x, [f[:1], r], "linear_native_row")
            return self._short(q, s, r, f, ids, v, inv, plan)
        if plan.scatter:
            if ids.numel() != inv.numel() or ids.shape[1] % 128 or n % 128:
                raise ValueError("Scatter requires full balanced slots")
            aq, sa, r, _ = _scatter(x, f[:1], r, inv, plan.grouped_scales)
        else:
            q, s = _prepare(x, [f[:1], r], "linear_input_row")
            aq, sa, r, _ = _gather(q[:n], s[:n], r[:n], ids, inv)
        return self._project(aq, sa, r, f, ids, v, inv, plan.gate)

    def _short(self, q, s, r, f, ids, v, inv, plan):
        if self.h != 128 or self.panel or plan.scatter or plan.grouped_scales:
            raise ValueError(
                "Short gates require native H128 banks without panels or scatter"
            )
        return short_bank(
            q,
            s,
            r,
            f,
            self.g,
            self.sg,
            self.b,
            self.sb,
            ids,
            v,
            inv,
            plan.gate != "short",
            plan.gate == "short_direct",
        )

    def _project(self, aq, sa, r, f, ids, v, inv, gate):
        _, z, sz = _product(
            aq,
            self.g,
            sa,
            self.sg,
            f[:2],
            [r],
            "gate_" + gate + "_row",
            16,
            experts=self.e,
            save_pre=False,
        )
        if self.panel:
            return _panel_project(
                z, self.b, sz, self.sb, f[2:], ids, v, inv, self.panel, True, True
            )
        out = _product(z, self.b, sz, self.sb, f[2:], [], "plain", 16, experts=self.e)[
            0
        ]
        return _reduce(out, ids, v, inv, True)


def _run(shape, config_key, phase, inputs):
    from ._moe_execution import allocate, execute, layout

    key, dtypes, sizes, views, outputs = layout(shape, config_key, phase)
    buffers = allocate(inputs[0], dtypes, sizes, views)
    execute(inputs, buffers, key)
    return tuple(buffers[i] for i in outputs)


class FrozenMX(nn.Module):
    """Control using identical SiTU activation and packed row-major MXFP8."""

    @torch.no_grad()
    def __init__(self, gu, w, config):
        super().__init__()
        from ._moe_saved import product_rejection
        from .moe import _config_key

        _validate_weights(gu, w)
        e, d, h = w.shape
        self.e, self.d, self.h = e, d, h
        shape = (128, d, e, 128, 1, h)
        p = config.prepared
        if (
            product_rejection(config, shape)
            or p.input_preparation != "quantize_once"
            or p.forward_glu_engine != "legacy"
            or p.gate_up.mma_schedule == "pingpong"
        ):
            raise ValueError("Expected packed row-major MXFP8 SiTU")
        self.key = _config_key(config)
        values = _run(shape, self.key, "situ_pack", [gu.flatten(0, 1), w.flatten(0, 1)])
        for name, t in zip(("g", "sg", "b", "sb"), values, strict=True):
            self.register_buffer(name, t)
        self.eval()

    def forward(self, x, ids, v, inv):
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("Frozen SiTU requires inference")
        _check_inputs(x, ids, v, inv, self.e, self.d, self.g.device, self.h)
        shape = (x.shape[0], self.d, self.e, ids.shape[1], inv.shape[1], self.h)
        return _run(
            shape,
            self.key,
            "situ_frozen_forward",
            [x, self.g, self.b, ids, v, inv, self.sg, self.sb],
        )[0]


class FrozenShared(nn.Module):
    """Shared SiTU keeps the dense 1x16 recipe, independent of routed weights."""

    @torch.no_grad()
    def __init__(self, gu, w):
        super().__init__()
        d, h = w.shape
        self.h = h
        _, ones, f = _peaks(gu.new_zeros((128, d)), gu, w, 0.5, False)
        self.register_buffer("outer", torch.stack((f[1], f[3])))
        g, sg = _prepare(gu, [f[1:2], ones[: 2 * h]], "linear_gu_row")
        b, sb = _prepare(w, [f[3:], ones[2 * h :]], "linear_down_row")
        for name, t in (("g", g), ("sg", sg), ("b", b), ("sb", sb)):
            self.register_buffer(name, t)

    def _run(self, x, plan):
        return self(x, plan.gate, plan.tile, plan.k128)

    def forward(self, x, gate="tma", tile="plain", k128=False):
        n = x.shape[0]
        x = _pad(x)
        r, f = _input_factors(x, self.outer, torch.compiler.is_compiling())
        q, s = _prepare(x, [f[:1], r], "linear_native_row")
        return self._project(q, s, r, f, gate, tile, k128)[:n]

    def _project(self, q, s, r, f, gate, tile, k128):
        _, z, sz = _product(
            q, self.g, s, self.sg, f[:2], [r], f"gate_{gate}_row", 16, save_pre=False
        )
        return _product(z, self.b, sz, self.sb, f[2:], [], tile, 16, k128)[0]


def _plans(x, ids, inv, h=128):
    full = (
        ids.numel() == inv.numel()
        and ids.shape[1] % 128 == 0
        and x.shape[0] % 128 == 0
        and x.shape[1] % 256 == 0
        and inv.shape[1] <= 8
    )
    # Keep the existing first plan. Screen the equivalent register gate
    # before varying the input preparation on short expert pools.
    plans = tuple(
        ForwardPlan(gate, scatter, grouped_scales=grouped)
        for gate in ("tma", "pingpong", "register")
        for scatter in ((True, False) if full else (False,))
        for grouped in ((False, True) if scatter else (False,))
    )
    if (
        h == 128
        and ids.shape[1] <= MAX_SHORT_SLOTS
        and inv.shape[1] <= 8
        and x.shape[1] <= 1024
    ):
        direct = x.shape[0] <= MAX_DIRECT_ROWS and x.shape[0] % 128 != 0
        short = (ForwardPlan("short_direct"),) if direct else ()
        short += (ForwardPlan("short_wide"),)
        if ids.shape[1] <= 16:
            return (plans[0], *short, ForwardPlan("short"), *plans[1:])
        return (plans[0], *short, ForwardPlan("register"), ForwardPlan("pingpong"))
    if ids.shape[1] <= 512:
        direct = ForwardPlan("register", full)
        return (plans[0], direct, *(p for p in plans[1:] if p != direct))
    return plans


def _with_inline(plans, bank, x, ids, inv):
    from ._inline_situ import schedules

    n, d = x.shape
    if (
        not bank.square_weights
        or bank.h != 128
        or bank.panel
        or inv.shape[1] > 8
        or (n > 512 and n % 128)
        or bank.e * 256 * d >= 2**31
    ):
        return plans
    extra = tuple(
        ForwardPlan(p.name) for p in schedules(d, ids.shape[1], shortlist=True)
    )
    # Retain the conservative initial plan and try both families early.
    return plans[:1] + extra[:1] + plans[1:2] + extra[1:] + plans[2:]


class FrozenSiTUMoE(nn.Module):
    """Snapshot preserving the BalancedMoE router and both expert recipes."""

    def __init__(
        self,
        source,
        policy,
        cache_dir,
        *,
        tune_shared_input=False,
        tune_inline_situ=False,
    ):
        from copy import deepcopy

        super().__init__()
        self.d_model = source.d_model
        self.router = deepcopy(source.router).requires_grad_(False)
        self.routed = FrozenNV(
            source.gate_up.weight,
            source.down.weight,
            square_weights=source.situ_square_weights,
            fixed_weight_scale=source.situ_fixed_weight_scale,
        )
        self.shared = nn.ModuleList(
            FrozenShared(g.weight, d.weight)
            for g, d in zip(source.shared_gate_up, source.shared_down, strict=True)
        )
        self.policy = policy.for_pass()
        self.cache_dir = (
            cache_dir if cache_dir is not None else source.autotune_cache_dir
        )
        if self.router.autotune == "balanced":
            self.router.tuning_policy = self.policy
            if self.cache_dir is not None:
                self.router.autotune_cache_dir = str(self.cache_dir)
            self.router._refresh_selection_spec()
        self._plans = {}
        self._shared_plans = {}
        self.tune_shared_input = tune_shared_input
        self.tune_inline_situ = tune_inline_situ
        self._reuse_plans = {}
        self.eval()

    def train(self, mode=True):
        if mode:
            raise RuntimeError("Frozen SiTU is inference only")
        return super().train(False)

    def _apply(self, fn, recurse=True):
        # A parent .half() or .to(dtype=...) would also cast the FP32 factors.
        if (
            fn(self.routed.outer.new_empty(0)).dtype != torch.float32
            or fn(self.router.projection_weight.new_empty(0)).dtype
            != self.router.projection_weight.dtype
        ):
            raise TypeError("Frozen SiTU cannot change dtype")
        self._plans.clear()
        self._shared_plans.clear()
        self._reuse_plans.clear()
        return super()._apply(fn, recurse)

    def forward(self, x, *, cu_seqlens=None):
        from .moe import BalancedMoE

        if self.training or torch.is_grad_enabled():
            raise RuntimeError("Frozen SiTU requires inference")
        shape = x.shape
        x, cu_seqlens = BalancedMoE._input_layout(self, x, cu_seqlens)
        ids, weights, inv = self.router(x, cu_seqlens=cu_seqlens)
        key = (
            x.device,
            x.shape[0],
            ids.shape[1],
            0 if cu_seqlens is None else cu_seqlens.numel() - 1,
        )
        plan = self._plans.get(key)
        if plan is None:
            plans = _plans(x, ids, inv, self.routed.h)
            if torch.compiler.is_compiling():
                plan = plans[0]
            else:
                from .autotune.frozen_situ import select_plan

                if self.tune_inline_situ:
                    plans = _with_inline(plans, self.routed, x, ids, inv)
                plan = select_plan(
                    self.routed,
                    (x, ids, weights, inv),
                    plans,
                    key[-1],
                    self.policy,
                    self.cache_dir,
                )
                self._plans[key] = plan
        if not self.shared:
            return self.routed(x, ids, weights, inv, plan).bfloat16().view(shape)

        from ._frozen_eden import _select_plan

        # All shared banks in a BalancedMoE have the same geometry.
        # The packed token matrix is independent of routing capacity.
        first = self.shared[0]
        shared_plan = _select_plan(
            first._run,
            x,
            first.h,
            self.d_model,
            True,
            self._shared_plans,
            self.policy,
            self.cache_dir,
        )
        reuse = False
        if self.tune_shared_input:
            reuse = self._reuse_plans.get(key, False)
            if key not in self._reuse_plans and not torch.compiler.is_compiling():
                from .autotune.frozen_situ import select_reuse

                reuse = select_reuse(
                    self, (x, ids, weights, inv), key[-1], plan, shared_plan
                )
                self._reuse_plans[key] = reuse
        return self._combine(x, ids, weights, inv, plan, shared_plan, reuse).view(shape)

    def _combine(self, x, ids, weights, inv, route, dense, reuse):
        if isinstance(reuse, str):
            from ._inline_situ import inline_shared

            bank = self.routed
            out, q, s, r, f = inline_shared(
                x,
                ids,
                weights,
                inv,
                bank.g,
                bank.sg,
                bank.b,
                bank.sb,
                bank.outer,
                [shared.outer for shared in self.shared],
                reuse,
                torch.compiler.is_compiling(),
            )
            for i, shared in enumerate(self.shared):
                out = (
                    out
                    + shared._project(
                        q, s, r, f[i + 1], dense.gate, dense.tile, dense.k128
                    ).float()
                )
            return out.bfloat16()
        if reuse:
            from ._frozen_banks import shared_input

            return shared_input(self, x, ids, weights, inv, route, dense)
        out = self.routed(x, ids, weights, inv, route)
        for shared in self.shared:
            out = out + shared._run(x, dense).float()
        return out.bfloat16()
