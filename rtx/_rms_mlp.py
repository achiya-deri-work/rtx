"""Pre-normalized MXFP8 SwiGLU execution and checkpoint policy."""

import torch
from torch import Tensor

from .runtime import BoundedCache

_PACK_WARPS = BoundedCache(128)


def _select_warps(x, role, run, outputs):
    """Cold, exact-output checked four-way packing search. Never retain examples."""
    from statistics import median

    from .autotune.calibration import _time_cuda

    key = (x.device.index, tuple(x.shape), role)
    winner = _PACK_WARPS.get(key)
    if winner is not None:
        return winner
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm auto RMSNorm packing before CUDA graph capture")
    run(4)
    expected = tuple(t.view(torch.uint8).clone() for t in outputs if t.numel())
    times = {}
    for count in (4, 2, 8, 1):
        run(count)
        actual = (t.view(torch.uint8) for t in outputs if t.numel())
        if not all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True)):
            raise RuntimeError("RMSNorm pack changed with warp count")
        times[count] = median(
            _time_cuda(lambda count=count: run(count), calls=8, samples=5)
        )
    winner = min(times, key=times.get)
    _PACK_WARPS[key] = winner
    return winner


def _outputs(x, policy):
    m, k = x.shape
    return (
        x.new_empty(m, dtype=torch.float32),
        x.new_empty((m, k) if policy != "checkpointed" else (0,)),
        x.new_empty((m, k) if policy != "standard" else (0,), dtype=torch.uint8),
        x.new_empty((m, k // 32) if policy != "standard" else (0,), dtype=torch.uint8),
    )


@torch.library.custom_op("rtx::rms_mlp_pack", mutates_args=(), device_types="cuda")
def _pack(
    x: Tensor, weight: Tensor, eps: float, policy: str, warps: int
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    return _pack_impl(x, weight, eps, policy, warps, None)


@torch.library.custom_op("rtx::residual_rms_mlp_pack", mutates_args=(), device_types="cuda")
def _residual_pack(
    x: Tensor, weight: Tensor, eps: float, policy: str, warps: int, residual: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    return _pack_impl(x, weight, eps, policy, warps, residual)


@_residual_pack.register_fake
def _fake_residual(x, weight, eps, policy, warps, residual):
    return (*_outputs(x, policy), torch.empty_like(x))


def _pack_impl(x, weight, eps, policy, warps, residual):
    from .kernels.rms_mlp import normalize
    from .runtime import validate_runtime_environment

    validate_runtime_environment()
    if (
        x.ndim != 2
        or not x.numel()
        or x.numel() > 2**31
        or x.size(1) > 4096
        or x.size(1) % 32
        or x.dtype != torch.bfloat16
        or weight.shape != (x.size(1),)
        or weight.dtype != torch.float32
        or weight.device != x.device
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or warps not in (0, 1, 2, 4, 8)
        or policy not in ("standard", "dual", "checkpointed")
        or not 0 < eps < float("inf")
    ):
        raise ValueError("invalid RMSNorm packing operands or schedule")
    with torch.cuda.device(x.device):
        # Contiguous slices can still have unaligned base pointers.
        if x.data_ptr() % 8:
            x = x.clone()
        if weight.data_ptr() % 16:
            weight = weight.clone()
        summed = None
        if residual is not None:
            if (residual.shape != x.shape or residual.device != x.device
                    or residual.dtype != x.dtype or not residual.is_contiguous()):
                raise ValueError("residual must match the contiguous BF16 branch")
            if residual.data_ptr() % 8:
                residual = residual.clone()
            summed = torch.empty_like(x)
        outputs = _outputs(x, policy)
        def run(count):
            normalize(x, weight, eps, policy, count, outputs, residual, summed)
        results = outputs if summed is None else (*outputs, summed)
        if not warps:
            warps = _select_warps(x, policy if summed is None else ("residual", policy), run, results)
        run(warps)
        return results


@_pack.register_fake
def _fake(x, weight, eps, policy, warps):
    return _outputs(x, policy)


@torch.compiler.assume_constant_result
def _key(m, k, h, o, config):
    from dataclasses import replace

    from ._mlp_schedules import training_default
    from .mlp import MXFP8MLPConfig, _config_key

    if config is None:
        config = replace(training_default(m, k, h, o), gate_backend="prequant")
    if not isinstance(config, MXFP8MLPConfig):
        raise TypeError("config must be MXFP8MLPConfig")
    q = config.gate_prequant.quant
    if (
        config.gate_backend != "prequant"
        or q.scale_layout != "row_major"
        or q.scale_rounding != "infinity"
    ):
        raise ValueError(
            "pre-norm requires prequant gate with row-major infinity-rounded scales"
        )
    return _config_key(config)


class _PreNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gu, down, w, eps, policy, warps, key, residual):
        from ._mlp_forward import forward
        from .mlp import _setup_backward

        ctx.fuse = policy == "checkpointed_fused"
        ctx.warps = warps
        if ctx.fuse:
            policy = "checkpointed"
        ctx.add = residual is not None
        if ctx.add:
            inv, z, q, s, x = _residual_pack(x, w, eps, policy, warps, residual)
        else:
            inv, z, q, s = _pack(x, w, eps, policy, warps)
        if policy == "standard":
            out = forward(z, gu, down, "silu", key)
        else:
            out = forward(x, gu, down, "silu", key, packed=(q, s))
        ctx.save_for_backward(
            x, gu, down, w, inv, z if policy != "checkpointed" else None
        )
        _setup_backward(ctx, x, gu, down, "silu", key)
        return (out, x) if ctx.add else out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy, dsum=None):
        from .mlp import _backward

        x, gu, down, w, inv, z = ctx.saved_tensors
        r = inv[:, None]
        if (
            ctx.fuse
            and (ctx.needs_input_grad[0] or ctx.needs_input_grad[3] or ctx.needs_input_grad[8])
            and ctx.needs_input_grad[1]
            and ctx.needs_input_grad[2]
        ):
            from .fp8_bwd import _mxfp8_dw_compiler_visible, _mxfp8_dx_compiler_visible

            dy = dy.contiguous()
            shape = x.new_empty((x.shape[0], down.shape[1]))
            dh = _mxfp8_dx_compiler_visible(dy, shape, down, ctx.keys[2])
            dz, dgu, hidden = _gate_backward(x, w, inv, gu, dh, ctx.key, ctx.warps)
            ddown = _mxfp8_dw_compiler_visible(dy, hidden, down, ctx.keys[2])
        else:
            if z is None:
                z = ((x.float() * r) * w).bfloat16()
            dz, dgu, ddown, _, _ = _backward(ctx, dy, normalized_inputs=(z, gu, down))
        dx = dw = None
        if dz is not None:
            u = x.float() * r
            if ctx.needs_input_grad[0] or ctx.needs_input_grad[8]:
                g = dz.float() * w
                dx = ((g - u * (g * u).mean(-1, keepdim=True)) * r).bfloat16()
            if ctx.needs_input_grad[3]:
                dw = (u * dz.float()).sum(0)
        if dsum is not None:
            dx = dsum if dx is None else dx + dsum
        return dx, dgu, ddown, dw, None, None, None, None, dx if ctx.add else None


def normalized_mlp(x, gu, down, w, eps, policy, warps, config, residual=None):
    from .mlp import _validate

    _validate(x, gu, down, "silu")
    k = x.shape[-1]
    if (
        not isinstance(w, Tensor)
        or w.shape != (k,)
        or w.device != x.device
        or not w.is_contiguous()
        or w.dtype not in (torch.float32, torch.bfloat16)
    ):
        raise ValueError(
            "norm_weight must be a contiguous BF16 or FP32 vector on the input device"
        )
    if not 0 < k <= 4096 or k % 32 or x.numel() > 2**31:
        raise ValueError(
            "pre-norm requires input width divisible by 32 up to 4096 and int32 indexing"
        )
    if policy not in ("standard", "dual", "checkpointed", "checkpointed_fused"):
        raise ValueError(
            "norm_policy must be standard, dual, checkpointed or checkpointed_fused"
        )
    if warps == "auto":
        warps = 0
    elif type(warps) is not int or warps not in (1, 2, 4, 8):
        raise ValueError("norm_warps must be auto, 1, 2, 4 or 8")
    if type(eps) not in (int, float) or not 0 < eps < float("inf"):
        raise ValueError("norm_eps must be finite and positive")
    m = x.numel() // k
    key = _key(m, k, down.size(1), down.size(0), config)
    if policy == "checkpointed_fused" and not fused_eligible(key, m, k):
        raise ValueError(
            "fused RMSNorm backward requires aligned prepared joint training"
        )
    if residual is not None and (residual.shape != x.shape or residual.dtype != x.dtype
                                 or residual.device != x.device or not residual.is_contiguous()):
        raise ValueError("residual must match the contiguous BF16 branch")
    y = _PreNorm.apply(x.view(m, k), gu, down, w.float(), float(eps), policy, warps, key,
                       None if residual is None else residual.view(m, k))
    if residual is not None:
        branch, summed = y
        return branch.view(*x.shape[:-1], down.size(0)), summed.view_as(x)
    return y.view(*x.shape[:-1], down.size(0))


@torch.compiler.assume_constant_result
def fused_eligible(key, m, k):
    from .mlp import _parse

    c = _parse(key)
    g = c.gate_backward
    if g is None or m % 128 or k % 128:
        return False
    b = g.dw.resolved_quant_b()
    return (
        c.backward_recompute == "joint"
        and c.recompute_backend == "prequant"
        and c.recompute.quant.scale_layout
        == c.recompute.resolved_weight_quant().scale_layout
        == "row_major"
        and c.recompute.quant.scale_rounding == b.scale_rounding == "infinity"
        and c.gradient_quantization == "separate"
        and c.hidden_quantization == "separate"
        and not c.backward_overlap
        and g.dw.backend == "decomposed"
        and g.dw.b_orientation == g.dw.a_orientation == "transpose"
        and b.scale_layout == "row_major"
        and (b.quant_math, b.quant_amax) == ("fp32", "fp32")
        and g.quant_schedule == "per_matmul"
    )


@torch.library.custom_op(
    "rtx::rms_mlp_gate_backward", mutates_args=(), device_types="cuda"
)
def _gate_backward(
    x: Tensor, w: Tensor, inv: Tensor, gu: Tensor, dh: Tensor, key: str, warps: int
) -> tuple[Tensor, Tensor, Tensor]:
    from dataclasses import replace

    from .configs.glu import prequant_recompute_rejection
    from .fp8_bwd import _intern_bwd_config, _launch_dx_out, _resolve_partial_bwd_runner
    from .kernels.mxfp8 import MXFP8Problem
    from .kernels.mxfp8_mlp import compile_prequant_glu_derivative
    from .kernels.mxfp8_quant import compile_mxfp8_quant, compile_mxfp8_transposed_quant
    from .kernels.mxfp8_saved import launch
    from .kernels.mxfp8_warp_reblock import WarpReblock
    from .mlp import _parse

    m, k = x.shape
    n = gu.shape[0]
    if (
        not fused_eligible(key, m, k)
        or warps not in (0, 1, 2, 4, 8)
        or min(m, n, k) <= 0
        or n % 2
        or gu.shape != (n, k)
        or dh.shape != (m, n // 2)
        or inv.shape != (m,)
        or w.shape != (k,)
        or any(
            t.device != x.device or not t.is_contiguous() or t.dtype != dt
            for t, dt in (
                (w, torch.float32),
                (inv, torch.float32),
                (x, torch.bfloat16),
                (gu, torch.bfloat16),
                (dh, torch.bfloat16),
            )
        )
    ):
        raise ValueError("incompatible RMSNorm derivative operands")
    c = _parse(key)
    prob = MXFP8Problem(m, n, k)
    if c.recompute.rejection(prob, "mxfp8") or prequant_recompute_rejection(
        c.recompute.gemm
    ):
        raise ValueError("unsupported prequantized gate derivative")
    gate_key = _intern_bwd_config(c.gate_backward)
    with torch.cuda.device(x.device):
        if w.data_ptr() % 16:
            w = w.clone()
        if gu.data_ptr() % 16:
            gu = gu.clone()
        if dh.data_ptr() % 16:
            dh = dh.clone()
        if x.data_ptr() % 16:
            x = x.clone()
        dp = x.new_empty((2 * m, n // 2))
        hidden = torch.empty_like(dh)
        grad = dp.view(m, n)
        dw, _, _, _ = _resolve_partial_bwd_runner(grad, x, gu, gate_key, "dw")
        q = x.new_empty((m, k), dtype=torch.float8_e4m3fn)
        s = x.new_empty((m, k // 32), dtype=torch.float8_e8m0fnu)
        # One read of the residual supplies two independently scaled operands.
        packs = (q, s, dw.quantized_b, dw.scales_b)

        def pack(count, packs=packs):
            launch(
                WarpReblock(False, 0, warps=count, normalized=True),
                m,
                k,
                x,
                w,
                inv,
                *packs,
            )

        pack(warps or _select_warps(x, "directional_backward", pack, packs))
        del packs, pack
        qw = q.new_empty((n, k))
        sw = s.new_empty((n, k // 32))
        compile_mxfp8_quant(
            n, k, c.recompute.resolved_weight_quant(), interleave_rows=True
        )(gu, qw, sw)
        gemm = replace(c.recompute.gemm, glu_silu_math=c.gate_up.glu_silu_math)
        compile_prequant_glu_derivative(
            MXFP8Problem(m, n, k), gemm, "silu", True, True
        )(q, qw, s, sw, dp, (dh, hidden))
        del q, s, qw, sw
        compile_mxfp8_transposed_quant(n, m, c.gate_backward.dw.quant_a)(
            grad, dw.quantized_a, dw.scales_a
        )
        dg = torch.empty_like(gu)
        dw.matmul(dg)
        # X is shape metadata only for the input adjoint.
        dz = torch.empty_like(x)
        _launch_dx_out(grad, x, gu, gate_key, dz)
        return dz, dg, hidden


@_gate_backward.register_fake
def _fake_gate(x, w, inv, gu, dh, key, warps):
    return torch.empty_like(x), torch.empty_like(gu), torch.empty_like(dh)


def tune_norm(x, gu, down, w, eps, policy, residual, config, spec, *, shortlist=None):
    """Compare complete forward/backward graphs at fixed storage and arithmetic."""
    from ._mlp_forward import _rejection
    from .autotune import attention_plans, pingpong
    from .autotune.core import stable_id
    from .autotune.effort import AutotunePolicy
    from .kernels.mxfp8 import MXFP8Problem
    from .mlp import _config_key, _parse

    k = x.shape[-1]
    m, h, o = x.numel() // k, down.shape[1], down.shape[0]
    seed = _parse(_key(m, k, h, o, config))
    schedules = [seed]
    if (seed.gate_backward is not None and seed.down_backward is not None
            and torch.cuda.get_device_capability(x.device) == (12, 0)):
        alt = pingpong.mlp(seed, gate=True)
        if (not _rejection(_config_key(alt), m, 2*h, k, o)
                and not alt.gate_backward.implementation_rejection(MXFP8Problem(m, 2*h, k))
                and not alt.down_backward.implementation_rejection(MXFP8Problem(m, o, h))
                and (policy != "checkpointed_fused" or fused_eligible(_config_key(alt), m, k))):
            schedules.append(alt)
    plans = [(c, warps) for warps in (4, 8, 2, 1) for c in schedules]
    spec["policy"]["predictor_heads"] = tuple(spec["policy"]["predictor_heads"])
    effort = AutotunePolicy(**spec["policy"]).for_pass(True)
    context = (str(w.dtype), policy, eps, residual is not None, o,
               stable_id([c.to_dict() for c in schedules]))

    def evaluate():
        with torch.inference_mode(False), torch.enable_grad():
            leaves = tuple(t.detach().requires_grad_() for t in
                           ((x, gu, down, w) if residual is None else (x, gu, down, w, residual)))
            gen = torch.Generator(device=x.device).manual_seed(810)
            dy = torch.randn((*x.shape[:-1], o), device=x.device, dtype=x.dtype, generator=gen)
            def run(i):
                c, count = plans[i]
                result = normalized_mlp(*leaves[:4], eps, policy, count, c,
                                        None if residual is None else leaves[-1])
                outputs = (result,) if residual is None else result
                grads = torch.autograd.grad(outputs, leaves, (dy,) if residual is None else (dy, leaves[0]))
                return (*outputs, *grads)
            return attention_plans.measure([(1, run)], indices, effort)

    indices = tuple(range(len(plans)))
    alternatives = [] if shortlist is not None else None
    winner = attention_plans.select("mxfp8_norm_mlp", (m, 2*h, k), context, 1, indices, effort,
                                    spec["cache_dir"], evaluate, cache_only=spec["mode"]=="cache",
                                    require_cached=spec.get("cache_miss")=="error", shortlist=alternatives)
    if shortlist is not None:
        shortlist.extend(plans[i] for i in alternatives)
    return plans[winner]
