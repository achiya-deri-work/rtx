"""Activation checkpointing for compiled MXFP8 transformer blocks."""

from torch.utils.checkpoint import (
    CheckpointPolicy,
    create_selective_checkpoint_contexts,
)


def _keep_packed(ctx, op, *args, **kwargs):
    # Saving a projection GEMM would pin the dense QKV activation. Save
    # the CuTe consumer's outputs instead, including its compact Q/K/V.
    if str(op) in (
        "rtx.study_cute_panels.default",
        "rtx.saved_mlp_bytes_v2.default",
        "rtx.selected_saved_mlp_bytes_v2.default",
    ):
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE


def mxfp8_checkpoint_contexts():
    """Retain CuTe attention state and explicitly saved MLP products.

    Use as context_fn for non-reentrant torch.utils.checkpoint around a
    pre-norm attention or MLP sublayer. Include both the normalization
    and its consumer. Fixed schedules should be selected before capture.
    This helper neither enables checkpointing nor changes precision.
    """
    return create_selective_checkpoint_contexts(_keep_packed)


def shared_mlp_config(tokens, width, hidden, out_features):
    """Build an explicit serial, reusing SwiGLU schedule for supported aligned shapes.

    Derivative and weight gradients use distinct quantization axes. Only
    storage is shared, and only between sequential write/consume chains.
    """
    from dataclasses import replace

    from ._mlp_schedules import training_default
    from .kernels.mxfp8 import MXFP8Problem

    if any(type(n) is not int or n <= 0 for n in (tokens, width, hidden, out_features)):
        raise ValueError("expected positive integer dimensions")
    config = training_default(tokens, width, hidden, out_features)

    def serial(leg, n, k, storage):
        if leg is None or leg.dx.backend != "decomposed" or leg.dw.backend != "decomposed":
            raise ValueError("shared scratch requires materialized backward operands")
        plan = replace(
            leg,
            stream_schedule="single",
            execution_order="dx_first",
            quant_schedule="per_matmul",
            operand_storage=storage,
        )
        reason = plan.implementation_rejection(MXFP8Problem(tokens, n, k))
        if reason:
            raise ValueError(reason)
        return plan

    return replace(
        config,
        backward_overlap=False,
        gate_backward=serial(config.gate_backward, 2 * hidden, width, "serial_reuse"),
        down_backward=serial(config.down_backward, out_features, hidden, "serial_reuse_partials"),
    )
