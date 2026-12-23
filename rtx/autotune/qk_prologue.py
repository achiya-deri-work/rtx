"""First-hit schedule selection for the standalone Q/K prologue."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import math
from pathlib import Path
import statistics
from typing import NamedTuple

import torch

from ..kernels.mxfp8 import MXFP8Problem
from ..runtime import BoundedCache
from .core import DiscreteKernelAdapter, KernelContext, TuningBudget, stable_id
from .effort import AutotunePolicy
from .legacy import DeviceFingerprint, default_cache_dir
from .measurement import measure_cuda_batches, runtime_timing_metadata
from .orchestrator import AutotuneOrchestrator, ConfirmationPolicy, NoEligibleTimingError, SequentialScheduler
from .outcomes import TrialOutcome, raise_if_fatal_device_context_error
from .runtime import checked_seed_validator, run_runtime_tuner
from .sampling import StructuralSearch
from .store import ResidualTuningStore
from .winners import load_runtime_winner, runtime_tuning_lock, runtime_winner_key, save_runtime_winner


class QKPrologueConfig(NamedTuple):
    rows: int
    warps: int
    head_tile: int = 1
    form: str = "baseline"


DEFAULT_CONFIG = QKPrologueConfig(8, 4)
DEFAULT_BACKWARD_CONFIG = QKPrologueConfig(32, 4)
_FAMILY = "qk_prologue"
_BACKWARD_FAMILY = "qk_prologue_backward"
_REVISION = 2
_SELECTIONS = BoundedCache(512)
_DEFAULT_POLICY = AutotunePolicy.preset("quick")


def _tile_extent(size, limit):
    return 1 << (max(1, min(size, limit)).bit_length() - 1)


@lru_cache(maxsize=128)
def _forward_candidates(tokens, heads, width, shared_affine):
    baseline = (
        QKPrologueConfig({32: 32, 64: 16, 128: 4}[width], 1 if width == 128 else 4),
        QKPrologueConfig(4, 2), QKPrologueConfig(16, 4), QKPrologueConfig(32, 4),
        QKPrologueConfig(8, 2), QKPrologueConfig(32, 8), QKPrologueConfig(64, 4),
    )
    if not shared_affine:
        return tuple(dict.fromkeys((DEFAULT_CONFIG, *baseline)))

    # The Q sweep favors more token rows for few heads and smaller tiles for
    # wide heads. Offer both high head sharing and a narrower, multi-token CTA.
    target_rows = {32: 64, 64: 32, 128: 16}[width]
    head_tile = _tile_extent(heads, target_rows)
    narrow_heads = max(1, head_tile // 2)
    compact_rows = _tile_extent(tokens, max(1, min(16, target_rows) // head_tile))
    wide_rows = _tile_extent(tokens, max(1, target_rows // head_tile))
    multi_rows = _tile_extent(tokens, min(64, 2 * target_rows // narrow_heads))
    compact = (compact_rows, 1 if width == 128 or compact_rows == 1 else 2, head_tile)
    wide = (wide_rows, 4, head_tile)
    multi = (multi_rows, 4 if multi_rows * narrow_heads <= 64 else 8, narrow_heads)
    opening, alternate = (compact, wide) if tokens <= 512 else (wide, compact)
    return tuple(dict.fromkeys((
        DEFAULT_CONFIG, QKPrologueConfig(*opening, "direct"), QKPrologueConfig(*opening, "fold"),
        baseline[0], QKPrologueConfig(*alternate, "direct"), QKPrologueConfig(*alternate, "fold"),
        QKPrologueConfig(*multi, "direct"), QKPrologueConfig(*multi, "fold"), *baseline,
    )))


@lru_cache(maxsize=128)
def _backward_candidates(tokens, heads, width):
    baseline = (
        DEFAULT_BACKWARD_CONFIG, QKPrologueConfig(16, 4), QKPrologueConfig(64, 4),
        QKPrologueConfig(16, 2), QKPrologueConfig(32, 8), QKPrologueConfig(64, 8),
    )
    if heads <= 1:
        return baseline
    head_tile = _tile_extent(heads, 8 if width <= 64 else 4)
    narrow_heads = max(2, head_tile // 2)
    group_rows = _tile_extent(tokens, 32 // head_tile)
    wide_rows = _tile_extent(tokens, 64 // narrow_heads)
    return tuple(dict.fromkeys((
        baseline[0], QKPrologueConfig(group_rows, 4, head_tile, "grouped"), baseline[1],
        QKPrologueConfig(wide_rows, 4, narrow_heads, "grouped"), baseline[2],
        QKPrologueConfig(group_rows, 2, head_tile, "grouped"),
        QKPrologueConfig(wide_rows, 8, narrow_heads, "grouped"), *baseline[3:],
    )))


def _backward_opening(candidates, tensors, workload, device_name):
    # Keep both grouped schedules and test 64 rows before the 16-row
    # baseline. The first two slots and the full portfolio are unchanged.
    if (device_name != "NVIDIA GeForce RTX 5090" or workload["state"] != "dense"
            or workload["grad_mask"] != 3 or workload["round_dy"]):
        return candidates
    dy, x, _, _, _, _, _, _, log_gain = tensors
    tokens, heads, width = _problem_shape(dy)
    if (log_gain is not None or dy.dtype != torch.bfloat16 or x.dtype != torch.bfloat16
            or not dy.is_contiguous() or not x.is_contiguous()
            or not 1024 <= tokens <= 8192 or not 4 <= heads <= 32 or width not in (32, 64, 128)):
        return candidates
    return (*candidates[:2], *candidates[3:5], candidates[2], *candidates[5:])


@lru_cache(maxsize=64)
def _portfolio_policy(policy, candidate_count, backward):
    policy = policy.for_pass(backward)
    return AutotunePolicy(
        max_trials=min(policy.max_trials, candidate_count), max_seconds=policy.max_seconds,
        warmup=policy.warmup, samples=policy.samples, calls_per_sample=policy.calls_per_sample,
        cache_behavior=policy.cache_behavior, seed=policy.seed,
        confirmation_repeats=policy.confirmation_repeats, finalist_rounds=policy.finalist_rounds,
        finalist_margin=policy.finalist_margin, finalist_reserve_fraction=policy.finalist_reserve_fraction,
    )


@lru_cache(maxsize=1)
def _source_revision():
    source = Path(__file__).resolve()
    kernel = source.parents[1] / "kernels" / "qk_prologue.py"
    return hashlib.sha256(source.read_bytes() + kernel.read_bytes()).hexdigest()


@lru_cache(maxsize=16)
def _device_identity(device):
    from cuda.bindings import driver
    import triton

    status, version = driver.cuDriverGetVersion()
    return DeviceFingerprint.current(device), {
        "triton_version": triton.__version__,
        "cuda_driver_version": version if status == driver.CUresult.CUDA_SUCCESS else None,
    }


def _layout(tensor):
    if tensor is None:
        return None
    return tuple(tensor.shape), tensor.stride(), str(tensor.dtype), tensor.data_ptr() % 16


def _encode(config):
    return config._asdict()


def _decode(payload, candidates):
    config = QKPrologueConfig(payload["rows"], payload["warps"], payload["head_tile"], payload["form"])
    if any(type(value) is not int for value in config[:3]) or config not in candidates:
        raise ValueError("invalid Q/K prologue tuning configuration")
    return config


def _sample_indices(size, limit, device):
    # Stride across the caller's token range and include the tail. Keep the
    # FP32 oracle bounded independently of the production input size.
    count = min(size, limit)
    return torch.arange(count, device=device) * (size - 1) // max(1, count - 1)


def _problem_shape(x):
    return math.prod(x.shape[:-2]), *x.shape[-2:]


def _token_indices(index, length):
    # Address a sampled token without flattening a strided or broadcast batch.
    return (index,) if length is None else (index // length, index % length)


def _effective_affine(affine, log_gain):
    return affine if log_gain is None else affine * log_gain.exp().unsqueeze(-1)


def _reference(x, affine, sin, cos, eps):
    indices = _sample_indices(_problem_shape(x)[0], 32, x.device)
    at = _token_indices(indices, x.shape[1] if x.ndim == 4 else None)
    values = x[at].float()
    rstd = (values.square().mean(dim=-1) + eps).rsqrt()
    left, right = (values * rstd.unsqueeze(-1) * affine).chunk(2, dim=-1)
    s = sin[at].unsqueeze(1)
    c = cos[at].unsqueeze(1)
    left_c, left_s, right_c, right_s = left * c, left * s, right * c, right * s
    rotated = torch.cat((left_c - right_s, right_c + left_s), dim=-1)
    magnitude = torch.cat((left_c.abs() + right_s.abs(), right_c.abs() + left_s.abs()), dim=-1)
    return indices, rotated, rstd, magnitude


def _close(actual, expected, error, rtol, atol):
    close = (error.isfinite() & (error <= atol + rtol * expected.abs())) | (actual == expected)
    return close | (actual.isnan() & expected.isnan())


def _check_outputs(outputs, indices, rotated, expected_rstd, magnitude, mx):
    payload, scales, rstd = outputs[:3]
    at = _token_indices(indices, payload.shape[1] if payload.ndim == 4 else None)
    actual_rstd = rstd[at]
    torch.testing.assert_close(actual_rstd, expected_rstd, rtol=2e-5, atol=2e-6, equal_nan=True)
    if not mx:
        actual = payload[at].float()
        expected = rotated.to(payload.dtype).float()
        error = (actual - expected).abs()
        # Direct and folded forms reorder the FP32 products. Use the terms
        # before subtraction to bound rounding when those products cancel.
        if not bool(_close(actual, expected, error, 2 * torch.finfo(payload.dtype).eps,
                           2e-6 + 4e-6 * magnitude).all()):
            raise AssertionError("Q/K prologue payload differs from the FP32 reference")
        return float(torch.where(error.isfinite(), error, 0.).amax())

    # Byte views keep index_select independent of float8 kernel coverage.
    actual = payload.view(torch.uint8)[at].view(payload.dtype).float()
    actual = actual.reshape(*rotated.shape[:-1], -1, 32)
    raw_scales = scales[at].to(torch.int32)
    values = rotated.reshape_as(actual)
    magnitude = magnitude.reshape_as(actual)
    amax = values.abs().amax(dim=-1)
    finite = amax.isfinite()
    powers = (amax.double() / 448).log2().ceil().clamp(-126, 127).int()
    expected_scales = powers + 127
    # A tiny FP32 RMS difference can move a scale across an exact power-of-two
    # boundary. Only accept adjacent codes at that boundary.
    boundary = torch.ldexp(torch.full_like(amax, 448.0), raw_scales.minimum(expected_scales) - 127)
    adjacent = ((raw_scales - expected_scales).abs() == 1) & (
        (amax - boundary).abs() <= 4e-6 * magnitude.amax(dim=-1)
    )
    invalid = (raw_scales < 1) | (raw_scales > 254) | ((raw_scales != expected_scales) & ~adjacent)
    if bool((finite & invalid).any()):
        raise AssertionError("E8M0 scale differs from the FP32 reference")

    scaled = torch.ldexp(values, (127 - raw_scales).unsqueeze(-1)).clamp(-448, 448)
    nearest = scaled.to(payload.dtype).float()
    error = (actual - scaled).abs()
    rounding_slack = 4e-6 * torch.ldexp(magnitude, (127 - raw_scales).unsqueeze(-1))
    allowed = (nearest - scaled).abs() + rounding_slack + 2e-6
    if bool((finite.unsqueeze(-1) & ~(error <= allowed)).any()):
        raise AssertionError("E4M3 payload differs from the reference rounding")
    if len(outputs) == 4:
        from ..qk_prologue import _residual_unit
        bits = outputs[3][at]
        delta = torch.cat((bits & 15, bits >> 4), -1).reshape_as(actual).float() - 8
        unit = _residual_unit(actual)
        best = ((scaled - actual) / unit).round().clamp(-7, 7)
        if bool((finite.unsqueeze(-1) & (
            (delta.abs() > 7) | ((actual + delta * unit - scaled).abs()
                               > (actual + best * unit - scaled).abs() + 2 * rounding_slack + 2e-6)
        )).any()):
            raise AssertionError("Q/K residual does not match the FP32 reference")
    return float(torch.where(finite.unsqueeze(-1), (actual - nearest).abs(), 0.).amax())


def _make_evaluator(x, affine, sin, cos, eps, mx, policy, *, log_gain=None, refined=False):
    from ..kernels.qk_prologue import forward

    indices, rotated, rstd, magnitude = _reference(x, _effective_affine(affine, log_gain), sin, cos, eps)
    if not bool(rotated.isfinite().any()):
        return None

    def run(config):
        return forward(x, affine, sin, cos, eps, mx, config.rows, config.warps,
                       log_gain=log_gain, form=config.form, head_tile=config.head_tile, refined=refined)

    def check(outputs):
        return _check_outputs(outputs, indices, rotated, rstd, magnitude, mx)

    return _evaluator(run, check, x.device, policy)


def _backward_reference(dy, x, affine, sin, cos, rstd, payload, scales, grad_mask, input_dtype, residual=None):
    tokens, heads, dim = _problem_shape(dy)
    length = dy.shape[1] if dy.ndim == 4 else None
    device = dy.device
    half = dim // 2
    need_dx, need_affine, need_sin, need_cos = (bool(grad_mask & bit) for bit in (1, 2, 4, 8))

    def terms(token_ids, head_ids, pairs, need_projection=False):
        columns = torch.cat((pairs, pairs + half))
        ti = _token_indices(token_ids[:, None, None], length)
        tr = _token_indices(token_ids[:, None], length)
        hi = head_ids[None, :, None]
        dy_rows = dy[(*ti, hi, columns)].float()
        weights = affine[head_ids[:, None], columns]
        s = sin[(*tr, pairs)].unsqueeze(1)
        c = cos[(*tr, pairs)].unsqueeze(1)
        inverse_rms = rstd[(*tr, head_ids)].unsqueeze(-1)
        g0, g1 = dy_rows.chunk(2, dim=-1)
        ga = torch.cat((g0 * c + g1 * s, g1 * c - g0 * s), dim=-1)
        y = None
        if payload is not None and (x is None or need_projection):
            packed = payload.view(torch.uint8)[(*ti, hi, columns)].view(payload.dtype).float()
            scale = scales[(*ti, hi, columns // 32)].view(torch.float8_e8m0fnu).float()
            if residual is not None:
                from ..qk_prologue import _residual_unit
                codes = residual[(*ti, hi, pairs)]
                delta = torch.cat((codes & 15, codes >> 4), -1).float() - 8
                packed = packed + delta * _residual_unit(packed)
            y = packed * scale
        if x is None:
            y0, y1 = y.chunk(2, dim=-1)
            determinant = s.square() + c.square()
            unrotated = torch.cat(((y0 * c + y1 * s) / determinant,
                                   (y1 * c - y0 * s) / determinant), dim=-1)
            normalized = unrotated / weights
        else:
            normalized = x[(*ti, hi, columns)].float() * inverse_rms
        return dy_rows, ga, normalized, weights, inverse_rms, y

    token_ids = _sample_indices(tokens, 32, device)
    head_ids = _sample_indices(heads, 4, device)
    pairs = _sample_indices(half, 8, device)
    columns = torch.cat((pairs, pairs + half))
    dx = dw = ds = dc = dx_magnitude = affine_magnitude = sine_magnitude = cosine_magnitude = None
    if need_dx or need_sin or need_cos:
        dy_rows, ga, normalized, weights, inverse_rms, y = terms(
            token_ids, torch.arange(heads, device=device), torch.arange(half, device=device), need_dx,
        )
        if need_dx:
            gx = ga * weights
            projection = gx * normalized if y is None else dy_rows * y
            correction = normalized * projection.mean(dim=-1, keepdim=True)
            dx = ((gx - correction) * inverse_rms).to(input_dtype)
            dx_magnitude = (gx.abs() + correction.abs()) * inverse_rms.abs()
        if need_sin or need_cos:
            g0, g1 = dy_rows.chunk(2, dim=-1)
            a0, a1 = (normalized * weights).chunk(2, dim=-1)
            if need_sin:
                first, second = g1 * a0, g0 * a1
                ds = (first - second).sum(dim=1)
                sine_magnitude = (first.abs() + second.abs()).sum(dim=1)
            if need_cos:
                first, second = g0 * a0, g1 * a1
                dc = (first + second).sum(dim=1)
                cosine_magnitude = (first.abs() + second.abs()).sum(dim=1)
    if need_affine:
        # dAffine reduces all tokens. Sample heads/channels and chunk the
        # reduction so even very long inputs need little oracle scratch.
        dw = torch.zeros((head_ids.numel(), columns.numel()), device=device, dtype=torch.float32)
        affine_magnitude = torch.zeros_like(dw)
        for start in range(0, tokens, 8192):
            chunk = torch.arange(start, min(tokens, start + 8192), device=device)
            _, ga, normalized, _, _, _ = terms(chunk, head_ids, pairs)
            contribution = ga * normalized
            dw += contribution.sum(dim=0)
            affine_magnitude += contribution.abs().sum(dim=0)
    magnitudes = (dx_magnitude, affine_magnitude, sine_magnitude, cosine_magnitude)
    return (dx, dw, ds, dc), token_ids, head_ids, columns, magnitudes


def _check_backward_outputs(outputs, reference):
    expected, token_ids, head_ids, columns, magnitudes = reference
    max_error = 0.
    for index, (actual, target, magnitude) in enumerate(zip(outputs, expected, magnitudes)):
        if target is None:
            if actual is not None:
                raise AssertionError("backward produced an unrequested gradient")
            continue
        if actual is None or actual.dtype != target.dtype:
            raise AssertionError("backward returned a missing or incorrectly typed gradient")
        if index == 1:
            actual = actual[head_ids[:, None], columns]
        else:
            dense = actual.ndim == (4 if index == 0 else 3)
            actual = actual[_token_indices(token_ids, actual.shape[1] if dense else None)]
        if actual.shape != target.shape:
            raise AssertionError("backward returned a gradient with the wrong shape")
        rtol = max(2e-4, 2 * torch.finfo(target.dtype).eps)
        actual, target = actual.float(), target.float()
        atol = 2e-6 if magnitude is None else 2e-6 + 3e-6 * magnitude
        error = (actual - target).abs()
        if not bool(_close(actual, target, error, rtol, atol).all()):
            raise AssertionError(f"Q/K gradient {index} differs from the FP32 reference")
        max_error = max(max_error, float(torch.where(error.isfinite(), error, 0.).amax()))
    return max_error


def _make_backward_evaluator(dy, x, affine, sin, cos, rstd, payload, scales, grad_mask, input_dtype,
                             policy, *, log_gain=None, round_dy=False, residual=None):
    from ..kernels.qk_prologue import backward

    reference_dy = dy.bfloat16() if round_dy else dy
    reference = _backward_reference(reference_dy, x, _effective_affine(affine, log_gain), sin, cos,
                                    rstd, payload, scales, grad_mask, input_dtype, residual)
    if not any(bool(grad.isfinite().any()) for grad in reference[0] if grad is not None):
        return None

    def run(config):
        return backward(
            dy, affine, sin, cos, rstd, x, payload, scales, input_dtype=input_dtype, log_gain=log_gain, round_dy=round_dy, residual=residual,
            rows=config.rows, warps=config.warps, form=config.form, head_tile=config.head_tile,
            need_dx=bool(grad_mask & 1), need_affine=bool(grad_mask & 2),
            need_sin=bool(grad_mask & 4), need_cos=bool(grad_mask & 8),
        )

    return _evaluator(run, lambda outputs: _check_backward_outputs(outputs, reference), dy.device, policy)


def _evaluator(run_config, check, device, policy):
    def evaluate(config, *, validate_only=False):
        def run():
            return run_config(config)

        try:
            outputs = run()
            max_abs_error = check(outputs)
            if validate_only:
                return TrialOutcome("ok", max_abs_error=max_abs_error)
            del outputs
            caller = torch.cuda.current_stream(device)
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(caller)
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.stream(stream):
                    for _ in range(policy.warmup):
                        run()
                    stream.synchronize()
                    # Avoid the graph context manager's device-wide sync
                    # and allocator cache eviction for every trial.
                    graph.capture_begin(capture_error_mode="thread_local")
                    try:
                        captured = run()
                    finally:
                        graph.capture_end()
                times, metadata = measure_cuda_batches(
                    graph.replay, samples=policy.samples, calls_per_sample=policy.calls_per_sample,
                    device=device,
                )
            finally:
                graph.reset()
            del captured
            return TrialOutcome("ok", median_ms=statistics.median(times), timings_ms=times,
                                max_abs_error=max_abs_error,
                                metadata={**metadata, **runtime_timing_metadata(times)})
        except Exception as error:
            raise_if_fatal_device_context_error(error)
            status = "correctness_error" if isinstance(error, AssertionError) else "runtime_error"
            return TrialOutcome(status, error=f"{type(error).__name__}: {error}"[:4000])

    return evaluate


@torch.no_grad()
def _tune(make_evaluator, candidates, policy, context, key, root):
    evaluate = make_evaluator(policy)
    if evaluate is None:
        return candidates[0]
    adapter = DiscreteKernelAdapter(
        context=context, initial_config=candidates[0], axes={"schedule": candidates},
        config_id_fn=lambda config: stable_id(_encode(config)), serialize_fn=_encode,
        deserialize_fn=lambda payload: _decode(payload, candidates), update_fn=lambda config, coordinate, value: value,
        evaluator=evaluate, rejection_fn=lambda config: None,
    )
    store = ResidualTuningStore(root / f"{context.family}_effort" / context.identifier)
    strategy = StructuralSearch(candidates)
    tuner = AutotuneOrchestrator(
        adapter, store, [strategy], SequentialScheduler(((strategy.name, None),)),
        TuningBudget(policy.max_trials, policy.max_seconds), seed=policy.seed,
        max_trials_includes_resumed=True, transfer_history=False,
        confirmation=ConfirmationPolicy(policy.confirmation_repeats, .02, True),
        progress=None,
    )
    tuner.effort_contract = policy.evidence_contract()
    tuner.finalist_rounds = policy.finalist_rounds
    tuner.finalist_margin = policy.finalist_margin
    if policy.finalist_rounds:
        tuner.finalist_reserve_s = policy.max_seconds * policy.finalist_reserve_fraction

    def search():
        try:
            return tuner.tune()
        except NoEligibleTimingError as error:
            if error.fallback_config is None:
                error.fallback_validation = checked_seed_validator(adapter, evaluate, store)
            raise

    result = run_runtime_tuner(search)
    save_runtime_winner(key, _encode(result.config), config_id=adapter.config_id(result.config),
                        root=root, median_ms=result.median_ms, tuning_evidence=result.tuning_evidence)
    return result.config


def _select(tensors, workload, family, candidates, make_evaluator, policy, cache_dir):
    primary = tensors[0]
    if policy is not None and not isinstance(policy, AutotunePolicy):
        raise TypeError("Q/K prologue tuning policy must be AutotunePolicy, None, or False")
    backward = family == _BACKWARD_FAMILY
    policy = _portfolio_policy(_DEFAULT_POLICY if policy is None else policy, len(candidates), backward)
    root = (default_cache_dir() if cache_dir is None else Path(cache_dir).expanduser()).absolute()
    layouts = tuple(_layout(tensor) for tensor in tensors)
    binding = (root, primary.device, family, layouts, tuple(workload.items()), policy)
    chosen = _SELECTIONS.get(binding)
    if chosen is not None:
        return chosen

    with torch.cuda.device(primary.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm the Q/K prologue before CUDA graph capture")
        fingerprint, software = _device_identity(primary.device)
        if backward:
            candidates = _backward_opening(candidates, tensors, workload, fingerprint.name)
        context = KernelContext(
            family, _REVISION, {"layouts": layouts, **workload},
            device=fingerprint.as_dict(), environment=software,
            tags={"source": _source_revision(), "effort": policy.evidence_contract(), "timing": "cuda_graph"},
        )
        key = runtime_winner_key(family, MXFP8Problem(*_problem_shape(primary)), fingerprint=fingerprint,
                                 variant=context.identifier, kernel_revision=_REVISION)
        def load():
            return load_runtime_winner(key, lambda payload: _decode(payload, candidates),
                                       root=root, tuning_policy=policy, backward=backward)

        chosen = load()
        if chosen is None:
            with runtime_tuning_lock(key, root=root):
                chosen = load()
                if chosen is None:
                    chosen = _tune(make_evaluator, candidates, policy, context, key, root)
        _SELECTIONS[binding] = chosen
        return chosen


def select_config(x, affine, sin, cos, eps, mx, policy=None, *, log_gain=None, cache_dir=None, refined=False):
    """Return the warmed or persistently installed forward schedule."""
    if policy is False or x.numel() == 0:
        return DEFAULT_CONFIG
    shared_affine = x.shape[-2] == 1 or affine.stride(0) == 0
    return _select(
        (x, affine, sin, cos, log_gain), {"eps": eps, "mxfp8": mx, **({"residual": 4} if refined else {})}, _FAMILY,
        _forward_candidates(*_problem_shape(x), shared_affine),
        lambda effort: _make_evaluator(x, affine, sin, cos, eps, mx, effort, log_gain=log_gain, refined=refined), policy, cache_dir,
    )


def select_backward_config(dy, x, affine, sin, cos, rstd, payload, scales, grad_mask,
                           policy=None, *, input_dtype=None, log_gain=None, cache_dir=None, round_dy=False, residual=None):
    """Return the backward schedule for the requested gradients and saved state."""
    if policy is False or not grad_mask or dy.numel() == 0:
        return DEFAULT_BACKWARD_CONFIG
    if input_dtype is None:
        input_dtype = dy.dtype if x is None else x.dtype
    state = "dense" if payload is None else ("mxfp8_output" if x is None else "mxfp8_input")
    args = (dy, x, affine, sin, cos, rstd, payload, scales, log_gain)
    if residual is not None:
        state = "mxfp8_residual4"
        args = (*args, residual)
    return _select(
        args,
        {"grad_mask": grad_mask, "state": state, "input_dtype": str(input_dtype), "round_dy": round_dy},
        _BACKWARD_FAMILY, _backward_candidates(*_problem_shape(dy)),
        lambda effort: _make_backward_evaluator(
            dy, x, affine, sin, cos, rstd, payload, scales, grad_mask, input_dtype, effort, log_gain=log_gain, round_dy=round_dy, residual=residual,
        ),
        policy, cache_dir,
    )
