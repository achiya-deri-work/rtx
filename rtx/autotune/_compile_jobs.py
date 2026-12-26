"""CPU-only factory descriptions. No user tensors, callables or compiled functions."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Job:
    module: str
    symbol: str
    args: tuple
    kwargs: tuple = ()


_EXPERT_FACTORIES = {
    "mxfp8_moe_buffers": {
        "compile_grouped_linear",
        "compile_dequant_hidden",
        "compile_expert_packed_gemm",
        "compile_expert_joint_recompute",
        "compile_expert_quant",
        "compile_packed_input_gather",
    },
    "mxfp8_moe": {"compile_movement", "compile_grouped_glu"},
    "mxfp8_moe_onchip": {"compile_onchip_experts"},
    "mxfp8_moe_dy": {"compile_routed_dy_quant"},
    "mxfp8_moe_warp_quant": {"compile_indexed_expert_transpose"},
    "mxfp8_moe_route_epilogue": {
        "compile_expert_route_gradient",
        "compile_route_gradient_reduce",
    },
}


def experts(shape, config, train):
    from .._moe_execution import layout, plan
    from ..moe import _config_key

    config_key = _config_key(config)
    phases = ("forward", "backward") if train else ("forward",)
    if config.family == "grouped_prepared" and config.prepared.active_prefix:
        return
    if train and config.training_state != "recompute":
        from .._moe_saved import _phases

        phases = _phases(config.saves_product, config.training_state == "saved_bf16_dw")
    for phase in phases:
        key, *_ = layout(shape, config_key, phase)
        builder, *_ = plan(key)
        for module, symbol, args, _ in builder.steps:
            if symbol in _EXPERT_FACTORIES.get(module, ()):
                yield Job(module, symbol, args)


def hard_routing(w, c):
    from .._routing_hard import _native_row_selection, _quota_factory
    from ..routing import _fused_columns, _wide_columns

    m, n, k = w["m"], w["n"], w["k"]
    capacity, rounds = m * k // n, w["repair_rounds"]
    segmented = c.segmented_quotas and m * k >= c.quota_threshold
    yield Job(
        *_quota_factory(
            m * k,
            n,
            k,
            segmented,
            c.quota_cache_items,
            c.quota_threads,
            c.quota_early_exit,
        )
    )
    yield Job("routing_selection", "compile_condition", (n, capacity, rounds))
    backend, threads = c.qb_backend, c.qb_threads
    if backend == "torch" or k == n:
        return
    if backend == "native_warp_fused" and _fused_columns(m, n):
        yield Job("routing_selection", "compile_fused_prices", (m, n, k, threads))
    else:
        wide = backend in ("native_warp_wide", "native_warp_fused") and _wide_columns(m, n)
        if backend in ("native_warp", "native_warp_wide", "native_warp_fused"):
            yield Job("routing_selection", "compile_warp_quantile", (m, n, k, threads))
        elif backend == "native":
            yield Job("routing_selection", "compile_quantile", (m, n, k, threads, False))
        yield Job(
            "routing_selection",
            "compile_quantile",
            (m, n, capacity, 1024 if wide else threads, True, wide, wide),
        )
    if _native_row_selection(backend, n):
        yield Job("routing_topk", "compile_select", (m, n, k))
        four = k == 4 and 32 < n <= 64
        if four:
            yield Job("routing_topk", "compile_repair_four", (0,))
        if not four or rounds > 16:
            yield Job("routing_topk", "compile_select", (m, n, min(n, max(2 * k, 16))))
        if rounds > 16:
            yield Job("routing_selection", "compile_condition", (n, capacity, 16))


def routing(w, tags, config):
    from .._routing_execution import _factories, layout

    m, n, k = w["m"], w["n"], w["k"]
    # The evaluator checks both directions even for forward-only timing.
    for phase in ("forward", "backward"):
        key, _ = layout(
            (m, n), k, w["sinkhorn_iterations"], tuple(config.to_token()), phase
        )
        for spec in _factories(key):
            yield Job(*spec)
        if config.metadata_backend == "cute" and (
            phase == "forward" or w["phase"] == "train"
        ):
            real = tags["workload"].get("real_tokens", m)
            yield Job(
                "routing_metadata",
                f"compile_metadata_{phase}",
                (m, n, k, real, config.metadata_threads),
            )


def dense_derivative(w, config):
    """Mirror the all-gradient derivative ABI in mlp._run_derivative.

    This path uses E8M0 scales, unlike the byte-scale prepared forward.
    Only prequant derivatives have a reusable object export.
    """
    from .._saved_mlp import gate_quant_eligible
    from ..kernels.mxfp8 import MXFP8Problem

    if w["phase"] != "train" or config.recompute_backend != "prequant":
        return
    m, k, h = w["m"], w["k"], w["h"]
    rec = config.recompute
    weight = rec.resolved_weight_quant()
    if rec.quant_launches == "dual":
        yield Job(
            "mxfp8_quant",
            "compile_mxfp8_dual_quant",
            (m, 2 * h, k, rec.quant, weight.scale_layout),
            (("interleave_weight", True),),
        )
    else:
        yield Job("mxfp8_quant", "compile_mxfp8_quant", (m, k, rec.quant))
        yield Job(
            "mxfp8_quant",
            "compile_mxfp8_quant",
            (2 * h, k, weight),
            (("interleave_rows", True),),
        )
    state = w.get("backward_state", "recompute")
    saved_pair = (
        state == "mxfp8"
        and config.saved_gate_quant
        and gate_quant_eligible(config, m, h)
    )
    joint = state == "recompute" and config.backward_recompute == "joint"
    gradient = saved_pair or (
        joint and config.gradient_quantization in ("recompute", "recompute_both")
    )
    hidden = joint and config.hidden_quantization == "recompute"
    transpose = saved_pair or (
        hidden and config.gradient_quantization == "recompute_both"
    )
    separate = joint and (gradient or config.joint_output_storage == "separate")
    gate = config.gate_backward

    def policy(q):
        return q.quant_math, q.quant_amax

    fp32 = ("fp32", "fp32")
    gemm = replace(rec.gemm, glu_silu_math=config.gate_up.glu_silu_math)
    yield Job(
        "mxfp8_mlp",
        "compile_prequant_glu_derivative",
        (
            MXFP8Problem(m, 2 * h, k),
            gemm,
            w["activation"],
            joint,
            separate,
            gradient,
            hidden,
            policy(gate.dx.quant_a) if gradient else fp32,
            policy(config.down_backward.dw.resolved_quant_b()) if hidden else fp32,
            transpose,
            policy(gate.dw.quant_a) if transpose else fp32,
            saved_pair and gate.dx.quant_a.scale_layout == "mma128",
            saved_pair and gate.dw.quant_a.scale_layout == "mma128",
        ),
    )


def _backward_quant(plan, m, n, k):
    """Match fp8_bwd._build_bwd_runner for the dense training projections."""
    if plan.quant_schedule in ("quad", "shared_g_quad"):
        yield Job("mxfp8_quant", "compile_mxfp8_backward_quad_quant",
                  (m, k, n, n, k, m, plan.dx.quant_a, plan.dx.resolved_quant_b()),
                  (("shared_g", plan.quant_schedule == "shared_g_quad"),))
    elif plan.quant_schedule != "vector_quad":
        for leg, rows, reduction in ((plan.dx, m, n), (plan.dw, n, m)):
            if leg.backend == "decomposed" and leg.quant_launches == "dual":
                yield Job("mxfp8_quant", "compile_mxfp8_oriented_dual_quant",
                          (rows, k, reduction, leg.quant_a),
                          (("b_config", leg.resolved_quant_b()),
                           ("a_orientation", leg.a_orientation),
                           ("b_orientation", leg.b_orientation)))


def dense(w, config):
    from .._mlp_forward import uses_prepared_forward
    from ..kernels.mxfp8 import MXFP8Problem

    m, k, h, o = (w[key] for key in ("m", "k", "h", "o"))

    if w["precision"] != "mxfp8" or k % 32 or h % 32:
        return
    if w["phase"] == "train":
        for plan, n, width in (
            (config.gate_backward, 2 * h, k),
            (config.down_backward, o, h),
        ):
            if plan is None:
                continue
            yield from _backward_quant(plan, m, n, width)
            for leg, problem in (
                (plan.dx, MXFP8Problem(m, width, n)),
                (plan.dw, MXFP8Problem(n, width, m)),
            ):
                if leg.backend != "decomposed":
                    continue
                packed = MXFP8Problem(
                    problem.m, problem.n, leg._packed_reduction_k(problem)
                )
                kwargs = {}
                if leg.reduction in (
                    "split_fp32_workspace",
                    "split_fp32_atomic",
                    "cluster_fp32",
                ):
                    kwargs.update(
                        split_reduction=leg.split_reduction,
                        reduction_tile=leg.reduction_tile,
                    )
                    if leg.reduction == "split_fp32_workspace":
                        kwargs["split_partition"] = leg.split_partition
                    else:
                        kwargs[
                            "atomic_output"
                            if leg.reduction == "split_fp32_atomic"
                            else "cluster_output"
                        ] = True
                yield Job(
                    "mxfp8_gemm",
                    "compile_mxfp8_gemm",
                    (packed, leg.gemm),
                    tuple(kwargs.items()),
                )
    yield from dense_derivative(w, config)
    if not uses_prepared_forward(config):
        if config.down_backend == "onchip":
            yield Job("mxfp8_mlp", "compile_mixed_down", (MXFP8Problem(m, o, h), config.down))
        return
    byte = (("_byte_scales", True),)
    if config.gate_backend == "prequant":
        gate = config.gate_prequant
        weight = gate.resolved_weight_quant()
        if gate.quant_launches == "dual":
            yield Job(
                "mxfp8_quant",
                "compile_mxfp8_dual_quant",
                (m, 2 * h, k, gate.quant, weight.scale_layout),
                byte + (("interleave_weight", True),),
            )
        else:
            yield Job("mxfp8_quant", "compile_mxfp8_quant", (m, k, gate.quant), byte)
            yield Job(
                "mxfp8_quant",
                "compile_mxfp8_quant",
                (2 * h, k, weight),
                byte + (("interleave_rows", True),),
            )
        gemm = replace(gate.gemm, glu_silu_math=config.gate_up.glu_silu_math)
        yield Job(
            "mxfp8_glu_prequant",
            "compile_prequant_glu",
            (MXFP8Problem(m, 2 * h, k), gemm, w["activation"], "mxfp8"),
            byte,
        )
    if config.down_backend == "onchip":
        yield Job(
            "mxfp8_mlp",
            "compile_mixed_down",
            (MXFP8Problem(m, o, h), config.down),
            byte,
        )
    else:
        yield Job("mxfp8_quant", "compile_mxfp8_quant", (o, h, config.down_quant), byte)
        yield Job(
            "mxfp8_gemm",
            "compile_mxfp8_gemm",
            (MXFP8Problem(m, o, h), config.down_gemm),
            byte,
        )


def jobs(context, config):
    w = context.workload
    if context.family == "mxfp8_balanced_experts":
        shape = tuple(
            w[k]
            for k in ("tokens", "d_model", "experts", "capacity", "top_k", "hidden")
        )
        yield from experts(shape, config, w["phase"] == "train")
    elif context.family == "balanced_routing":
        from ..routing import RoutingKernelConfig

        # Correctness also runs a canonical hard assignment for exact ID comparison.
        yield from hard_routing(w, RoutingKernelConfig())
        yield from hard_routing(w, config)
        yield from routing(w, context.tags, config)
    elif context.family == "mxfp8_recompute_mlp":
        yield from dense(w, config)
