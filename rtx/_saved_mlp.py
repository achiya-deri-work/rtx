"""Keep the actual gated product for down dW across native MLP launches."""
from dataclasses import replace
from functools import lru_cache

import torch
from torch import Tensor

from ._execution_plan_token import PLAN_TOKEN_BYTES, read_plan_token, write_plan_token
# Cached SiTU backwards can run without retracing _grad. Register the shared
# dequant op and its Inductor launcher when the saved operators are loaded.
from .mlp import _dequant_op


def check_state(state):
    if state not in ("recompute", "bf16", "mxfp8"):
        raise ValueError("backward_state must be recompute, bf16 or mxfp8")


def _check_saved_state(state):
    if state not in ("bf16", "mxfp8"):
        raise ValueError("saved MLP requires backward_state='bf16' or 'mxfp8'")


def _pack(hidden):
    from .configs.mxfp8 import MXFP8QuantConfig
    from .kernels.mxfp8_quant import compile_mxfp8_quant

    m, h = hidden.shape
    groups = (h + 31) // 32
    data = hidden.new_empty((m, groups * 32), dtype=torch.float8_e4m3fn)
    codes = hidden.new_empty((m, groups), dtype=torch.uint8)
    compile_mxfp8_quant(m, h, MXFP8QuantConfig(), _byte_scales=True)(hidden, data, codes)
    return data, codes


def _storage(hidden, codes, h, state):
    if state == "mxfp8":
        return _pack(hidden) if codes is None else (hidden, codes)
    if codes is not None:
        hidden = _dequant_op(hidden, codes, h)
    return hidden, hidden.new_empty((0,), dtype=torch.uint8)


def _forward(x: Tensor, gu: Tensor, down: Tensor, activation: str, key: str, state: str,
              selected: bool) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """A static config is part of the graph. Live selections travel with their own forward."""
    _check_saved_state(state)
    with torch.cuda.device(x.device):
        y = x.new_empty((*x.shape[:-1], down.size(0)))
        if activation == "situ":
            from .fp4_mlp import _parse, _run_forward, _validate
            if selected:
                from ._nvfp4_mlp_autotune import _select
                key = _select(x, gu, down, key, True, backward_state=state)
            config = _parse(key)
            _validate(x, gu, down, config)
            hidden, codes = _run_forward(x, gu, down, config, y, return_hidden=True)
        else:
            from .mlp import _parse, _run_forward, _validate
            _validate(x, gu, down, activation)
            if selected:
                from ._mlp_autotune import _select
                key = _select(x, gu, down, activation, key, True, backward_state=state)
            hidden, codes = _run_forward(x, gu, down, activation, _parse(key), y,
                                         config_key=key, return_hidden=True)
        data, scales = _storage(hidden, codes, down.size(1), state)
        token = x.new_empty((0,), dtype=torch.uint8)
        if selected:
            token = torch.empty(PLAN_TOKEN_BYTES, dtype=torch.uint8, device="cpu")
            write_plan_token(token, key)
        # Carry nondifferentiable E4M3 storage as bytes across the private
        # dispatcher boundary. Restore its dtype only at the decoder.
        return y, data.view(torch.uint8) if state == "mxfp8" else data, scales, token


def _fake(x, gu, down, activation, key, state, selected):
    _check_saved_state(state)
    if activation == "situ":
        import json
        from .fp4_mlp import NVFP4MLPConfig, _parse, _validate
        config = NVFP4MLPConfig.from_dict(json.loads(key)["initial"]) if selected else _parse(key)
        _validate(x, gu, down, config)
    else:
        from .mlp import _validate
        _validate(x, gu, down, activation)
    m, h = x.numel() // x.size(-1), down.size(1)
    g = (h + 31) // 32
    y = x.new_empty((*x.shape[:-1], down.size(0)))
    packed = state == "mxfp8"
    data = x.new_empty((m, g * 32), dtype=torch.uint8) if packed else x.new_empty((m, h))
    scales = x.new_empty((m, g) if packed else (0,), dtype=torch.uint8)
    token = torch.empty(PLAN_TOKEN_BYTES, dtype=torch.uint8, device="cpu") if selected else scales.new_empty((0,))
    return y, data, scales, token


@lru_cache(maxsize=128)
def _derivative_key(key):
    # Recompute only the two derivatives. The joint schedule would write a
    # second product or quantize it directly into the down-dW scratch.
    from .mlp import _config_key, _parse
    return _config_key(replace(_parse(key), backward_recompute="two_pass",
                               gradient_quantization="separate", hidden_quantization="separate",
                               backward_overlap=False))


def gate_quant_eligible(config, m, h):
    """The two consumers require distinct, completely populated operands."""
    gate = config.gate_backward
    tile = config.recompute.gemm
    if (not config.saved_reblock or config.recompute_backend != "prequant"
            or tile.glu_grad_store != "exchange" or tile.glu_grad_load == "shared"
            or m % 32 or h % 32 or gate is None or gate.operand_storage != "separate"
            or gate.quant_schedule != "per_matmul" or gate.stream_schedule != "dual_stream"):
        return False
    for leg in (gate.dx, gate.dw):
        a = leg.quant_a
        if (leg.backend != "decomposed" or leg.quant_launches != "separate"
                or a.scale_layout not in ("mma128", "row_major")
                or (a.quant_math, a.quant_amax) != ("fp32", "fp32")
                or a.scale_rounding != tile.scale_rounding):
            return False
    # The final CTA owns any zero-fill for the native dW reduction.
    return (gate.dw.quant_a.scale_layout != "mma128"
            or (m + tile.tile_m - 1) // tile.tile_m * tile.tile_m >= (m + 127) // 128 * 128)


def _prepare_gate(x, gu, dh, activation, config, gate_key):
    from .fp8_bwd import _bwd_runner_for_shape
    from .kernels.mxfp8 import MXFP8Problem
    from .mlp import _run_derivative

    m, h = dh.shape
    gate = _bwd_runner_for_shape(MXFP8Problem(m, 2*h, x.shape[1]), gate_key, x.device)
    scales = gate.dx.scales_a
    if scales.ndim == 2:
        scales = scales.view(2*m, h//32)
    # Both destinations belong to the stream-keyed runner. The ordinary
    # derivative output is unused, so dH supplies the unread ABI argument.
    _run_derivative(x, gu, dh, activation, config, dh,
                    gradient_out=(gate.dx.quantized_a.view(2*m, h), scales),
                    gradient_transpose_out=(gate.dw.quantized_a, gate.dw.scales_a))
    return gate


def gate_transposes_eligible(config, m, k, h):
    """Both B operands must be full native tiles with independent FP32 scales."""
    if not config.saved_gate_quant or not gate_quant_eligible(config, m, h):
        return False
    if any(d <= 0 or d % 128 for d in (m, k, 2 * h)) or max(m, 2 * h) * k >= 2**31:
        return False
    for leg in (config.gate_backward.dx, config.gate_backward.dw):
        q = leg.resolved_quant_b()
        if leg.b_orientation != "transpose" or (
            q.scale_layout, q.quant_math, q.quant_amax, q.scale_rounding
        ) != ("mma128", "fp32", "fp32", "infinity"):
            return False
    return True


def down_pack_eligible(config, m, o, h):
    down = config.down_backward
    if (down is None or down.operand_storage != "separate" or config.saved_reblock_warps
            or any(d <= 0 or d % 128 for d in (m, o, h))
            or max(m * o, m * h, o * h) >= 2**31):
        return False
    for leg in (down.dx, down.dw):
        if leg.backend != "decomposed" or leg.b_orientation != "transpose":
            return False
        for q in (leg.quant_a, leg.resolved_quant_b()):
            if (q.scale_layout, q.quant_math, q.quant_amax, q.scale_rounding) != (
                "mma128", "fp32", "fp32", "infinity"
            ):
                return False
    return True


def _pack_down(dy, dh, down, data, codes, key):
    from .fp8_bwd import _resolve_partial_bwd_runner
    from .kernels.mxfp8_vector_quad import SavedDown, launch

    # Both runners are owned by this stream. The auxiliary dW stream waits
    # for the packed data, and rejoins before either buffer can be reused.
    dx, *_ = _resolve_partial_bwd_runner(dy, dh, down, key, "dx")
    dw, *_ = _resolve_partial_bwd_runner(dy, dh, down, key, "dw")
    m, o = dy.shape
    launch(SavedDown(m, o, data.size(1)), m, o, dy, down, data, codes,
           dx.quantized_a, dx.quantized_b, dw.quantized_a, dw.quantized_b,
           dx.scales_a, dx.scales_b, dw.scales_a, dw.scales_b)
    dx.matmul(dh)
    return dw


def _consume_gate(gate, x, gu, config):
    dx, dg = torch.empty_like(x), torch.empty_like(gu)
    m, k = x.shape
    if (config.saved_vector_pack != "none" and not (x.data_ptr() % 8 or gu.data_ptr() % 8)
            and gate_transposes_eligible(config, m, k, gu.size(0) // 2)):
        from .kernels.mxfp8_vector_quad import GateTransposes, launch

        launch(GateTransposes(m, gu.size(0), k), m, gu.size(0), x, gu,
               gate.dw.quantized_b, gate.dx.quantized_b, gate.dw.scales_b, gate.dx.scales_b)
    else:
        gate.dx.quant_b(gu, gate.dx.quantized_b, gate.dx.scales_b)
        gate.dw.quant_b(x, gate.dw.quantized_b, gate.dw.scales_b)
    caller = torch.cuda.current_stream(x.device)
    gate.dw_stream.wait_stream(caller)
    try:
        with torch.cuda.stream(gate.dw_stream):
            gate.dw.matmul(dg)
        gate.dx.matmul(dx)
    finally:
        caller.wait_stream(gate.dw_stream)
    return dx, dg


def _packed_backward(x, gu, down, dy, data, codes, activation, key, keys, overlap):
    from .fp8_bwd import _resolve_partial_bwd_runner
    from .mlp import _derivative_launch, _overlap_stream, _parse
    from ._mlp_autotune import independent_dx, _independent_bwd_launch
    from .kernels.mxfp8_saved_dw import reblock

    _, gate_key, down_key = keys
    x2 = x.view(-1, x.size(-1))
    dy = dy.view(-1, down.size(0))
    # dX uses only dy and weights. Fill its fresh shape buffer in place.
    config = _parse(key)
    dh = x.new_empty(data.shape)
    prepared = None
    if (config.saved_vector_pack == "both" and down_pack_eligible(config, *dy.shape, dh.size(1))
            and not (dy.data_ptr() % 8 or down.data_ptr() % 8 or data.data_ptr() % 4)):
        prepared = _pack_down(dy, dh, down, data, codes, down_key)
    else:
        dh = independent_dx(dy, dh, down, down_key, shape_only=True)
    if config.saved_gate_quant and gate_quant_eligible(config, *dh.shape):
        gate = _prepare_gate(x2, gu, dh, activation, config, gate_key)
    else:
        gate = None
        dp = _derivative_launch(x2, gu, dh, activation, key)
    dd = torch.empty_like(down)
    caller = torch.cuda.current_stream(x.device)
    stream = _overlap_stream(x.device.index, int(caller.cuda_stream)) if overlap else caller
    if overlap:
        stream.wait_stream(caller)
    try:
        with torch.cuda.stream(stream):
            runner = prepared
            if runner is None:
                runner, *_ = _resolve_partial_bwd_runner(dy, dh, down, down_key, "dw")
                reblock(dy, data, codes, runner, config.saved_reblock_warps)
            runner.matmul(dd)
        del dh
        if gate is None:
            dx, dg = _independent_bwd_launch(dp, x2, gu, gate_key)
        else:
            dx, dg = _consume_gate(gate, x2, gu, config)
    finally:
        # Even a failed compile on the other branch must retire stream uses
        # before caller-owned saved tensors and scratch can be recycled.
        if overlap:
            caller.wait_stream(stream)
    return dx.view_as(x), dg, dd


def _saved_backward(x, gu, down, dy, hidden, codes, token, activation, key, need_x, need_gu, need_down):
    if token.is_cpu:
        key = read_plan_token(token)
    if codes is not None:
        from .mlp import _parse, _backward_keys, _validate
        from .fp8_bwd import _CONFIGS
        from .kernels.mxfp8_saved_dw import eligible
        _validate(x, gu, down, activation)
        m, h = x.numel() // x.size(-1), down.size(1)
        groups = (h + 31) // 32
        if (hidden.shape != (m, groups*32) or codes.shape != (m, groups)
                or dy.shape != (*x.shape[:-1], down.size(0)) or dy.dtype != x.dtype
                or dy.device != x.device or not dy.is_contiguous()
                or not (need_x and need_gu and need_down)
                or any(t.device != x.device or t.dtype != torch.uint8 or not t.is_contiguous()
                       for t in (hidden, codes))):
            raise ValueError("incompatible packed saved MLP operands")
        cfg = _parse(key)
        derivative = _derivative_key(key)
        keys = _backward_keys(derivative, m, x.size(-1), h, down.size(0))
        if cfg.saved_reblock and eligible(m, h, down.size(0), _CONFIGS[keys[-1]]):
            with torch.cuda.device(x.device):
                return _packed_backward(x, gu, down, dy, hidden, codes, activation,
                                        derivative, keys, cfg.backward_overlap)
        hidden = _dequant_op(hidden.view(torch.float8_e4m3fn), codes, h)
    if (hidden.shape != (x.numel() // x.size(-1), down.size(1))
            or dy.shape != (*x.shape[:-1], down.size(0))
            or any(t.device != x.device or t.dtype != torch.bfloat16 or not t.is_contiguous()
                   for t in (hidden, dy))):
        raise ValueError("incompatible saved hidden or MLP gradient")
    with torch.cuda.device(x.device):
        if activation == "situ":
            from .fp4_mlp import _parse, _run_backward, _validate
            _validate(x, gu, down, _parse(key))
            return _run_backward(x, gu, down, dy, key, need_x, need_gu, need_down, saved_hidden=hidden)
        from .mlp import _backward, _backward_keys, _parse, _validate
        from ._mlp_autotune import _BackwardContext
        _validate(x, gu, down, activation)
        overlap = _parse(key).backward_overlap
        key = _derivative_key(key)
        keys = _backward_keys(key, x.numel() // x.size(-1), x.size(-1), down.size(1), down.size(0))
        ctx = _BackwardContext((x, gu, down), activation, key, keys, False, overlap,
                               (need_x, need_gu, need_down))
        return _backward(ctx, dy, independent_outputs=True, saved_hidden=hidden)[:3]


def _grad_fake(x, gu, down, dy, hidden, codes, token, activation, key, need_x, need_gu, need_down):
    return tuple(torch.empty_like(v) if need else None for v, need in
                 zip((x, gu, down), (need_x, need_gu, need_down)))


def _down_only(dy: Tensor, hidden: Tensor, down: Tensor, token: Tensor,
               key: str, k: int, nvfp4: bool) -> Tensor:
    """Use the forward's schedule without retaining its input or gate/up weights."""
    from ._mlp_autotune import independent_dw
    if nvfp4:
        from .fp4_mlp import _backward_keys
    else:
        from .mlp import _backward_keys
    if token.is_cpu:
        key = read_plan_token(token)
    m, h = hidden.shape
    with torch.cuda.device(down.device):
        dw_key = _backward_keys(key, m, k, h, down.size(0))[-1]
        return independent_dw(dy, hidden, down, dw_key)


def _down_only_fake(dy, hidden, down, token, key, k, nvfp4):
    return torch.empty_like(down)


def _setup(ctx, inputs, output):
    x, gu, down, ctx.activation, ctx.key, ctx.state, selected = inputs
    ctx.mark_non_differentiable(*output[1:])
    ctx.set_materialize_grads(False)
    _, data, scales, token = output
    ctx.k = x.size(-1)
    if not any(ctx.needs_input_grad[:2]):
        x = gu = None
    ctx.save_for_backward(x, gu, down, data, scales, token)


def _grad(ctx, dy, _data, _scales, _token):
    x, gu, down, data, scales, token = ctx.saved_tensors
    from .mlp import _parse
    packed = (ctx.state == "mxfp8" and ctx.activation != "situ" and all(ctx.needs_input_grad[:3])
              and (token.is_cpu or _parse(ctx.key).saved_reblock))
    hidden = data
    if ctx.state == "mxfp8" and not packed:
        hidden = _dequant_op(data.view(torch.float8_e4m3fn), scales, down.size(1))
    backward, down_only = _selected_grads if token.is_cpu else _static_grads
    if x is None:
        dw = down_only(dy.reshape(-1, down.size(0)).contiguous(), hidden, down, token,
                        ctx.key, ctx.k, ctx.activation == "situ")
        return None, None, dw, None, None, None, None
    return (*backward(x, gu, down, dy.contiguous(), hidden, scales if packed else None, token, ctx.activation,
                      ctx.key, *ctx.needs_input_grad[:3]), None, None, None, None)


def _register(prefix, tags):
    def op(suffix, fn, fake, schema=None):
        result = torch.library.custom_op("rtx::" + prefix + suffix, fn, mutates_args=(),
                                         device_types="cuda", tags=tags, schema=schema)
        result.register_fake(fake)
        return result

    # AOTAutograd caches backward by the forward graph. Version both ends.
    forward = op("_bytes_v2", _forward, _fake)
    forward.register_autograd(_grad, setup_context=_setup)
    backward = op("_backward_v2", _saved_backward, _grad_fake,
                  "(Tensor x, Tensor gu, Tensor down, Tensor dy, Tensor hidden, Tensor? codes, Tensor token, "
                  "str activation, str key, bool need_x, bool need_gu, bool need_down) "
                  "-> (Tensor?, Tensor?, Tensor?)")
    return forward, (backward, op("_down_only", _down_only, _down_only_fake))


# Keep the host plan handoff out of automatic CUDA graph partitions. Fixed
# schedules have only CUDA buffers and can be captured without staging.
saved_mlp, _static_grads = _register("saved_mlp", ())
selected_saved_mlp, _selected_grads = _register("selected_saved_mlp", (torch.Tag.cudagraph_unsafe,))
