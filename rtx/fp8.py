"""Torch frontend for fused MXFP8 linear layers on RTX Blackwell GPUs."""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
from dataclasses import asdict, dataclass, replace
from threading import RLock
from typing import TYPE_CHECKING, Literal
import torch
from torch import nn
from torch._library._out_variant import register_out_variant

from .formats import MXFP8Tensor, make_mxfp8_tensor
from .formats.common import (
    PACKED_OPERAND_SCHEMA_VERSION,
    SCALE_LAYOUT_CODES,
    reject_packed_dtype_conversion,
)
from .formats.mxfp8 import (
    mxfp8_matrix_shape,
    mxfp8_orientation,
    mxfp8_qdata_2d,
    mxfp8_scale_layout,
    mxfp8_scales_for_kernel,
    validate_mxfp8_tensor,
)
from .configs import MXFP8GemmConfig, MXFP8QuantConfig
from .kernels.mxfp8 import (
    DEFAULT_MXFP8_FWD_CONFIG,
    MXFP8FwdConfig,
    MXFP8Problem,
    fwd_config_from_dict,
    fwd_config_to_dict,
)
from .runtime import BoundedCache, load_kernel_symbol, runner_cache_limit
from ._workspace import persistent_scratch
from .types import AutotuneMode, CanonicalAutotuneMode, MXFP8Backend

if TYPE_CHECKING:
    from .autotune import CoordinateDescentPolicy
    from .kernels.mxfp8_bwd import MXFP8BwdConfig

WeightMode = Literal["dynamic", "prequantized"]

# This revision is part of every compiler-visible forward token. Increment it
# whenever lowering/ABI behavior changes so AOTInductor cannot revive a stale
# generated wrapper whose graph otherwise has identical tensor guards.
MXFP8_FRONTEND_REVISION = 9


def _normalize_mxfp8_backend(backend: MXFP8Backend) -> Literal[
    "auto", "fused", "materialized"
]:
    """Canonicalize the historical ``prequant`` public alias."""

    if backend == "prequant":
        return "materialized"
    if backend not in ("auto", "fused", "materialized"):
        raise ValueError(
            "backend must be auto, fused, or materialized; "
            f"got {backend!r}"
        )
    return backend


def compile_mxfp8_fwd(*args, **kwargs):
    return load_kernel_symbol("mxfp8_fwd", "compile_mxfp8_fwd")(*args, **kwargs)


def compile_mxfp8_gemm(*args, **kwargs):
    return load_kernel_symbol("mxfp8_gemm", "compile_mxfp8_gemm")(*args, **kwargs)


def compile_mxfp8_quant(*args, **kwargs):
    return load_kernel_symbol("mxfp8_quant", "compile_mxfp8_quant")(*args, **kwargs)


def compile_mxfp8_dual_quant(*args, **kwargs):
    return load_kernel_symbol("mxfp8_quant", "compile_mxfp8_dual_quant")(
        *args, **kwargs
    )


@dataclass(frozen=True, slots=True)
class MXFP8PrequantConfig:
    """Schedules for materialize-once quantization plus native-scale GEMM."""

    quant: MXFP8QuantConfig = MXFP8QuantConfig(
        load_bits=32,
        maxrregcount=96,
        persistent_waves=6,
        quant_amax="fp32",
        quant_math="fp32",
        scale_layout="mma128",
    )
    gemm: MXFP8GemmConfig = MXFP8GemmConfig(
        atom_layout_m=4,
        b_swizzle="128b",
        consumer_registers=232,
        producer_registers=64,
        scale_role="tma",
        scale_layout="mma128",
    )
    # A dual launch has less launch overhead, while independent launches can
    # use different schedules for M and N and may overlap better on a stream.
    quant_launches: str = "dual"
    weight_quant: MXFP8QuantConfig | None = None
    weight_scale_layout: str | None = None
    # cudaLimitMaxL2FetchGranularity is process-global. It is represented for
    # isolated experiments, but heterogeneous runtime graphs must select one
    # process policy through RTX_L2_FETCH_GRANULARITY instead of switching it
    # between individual kernels.
    l2_fetch_granularity: int | None = None

    def resolved_weight_quant(self) -> MXFP8QuantConfig:
        layout = self.weight_scale_layout or self.quant.scale_layout
        if self.weight_quant is None:
            return replace(self.quant, scale_layout=layout)
        if self.weight_scale_layout is not None and (
            self.weight_quant.scale_layout != self.weight_scale_layout
        ):
            return replace(self.weight_quant, scale_layout=self.weight_scale_layout)
        return self.weight_quant

    def normalized(self) -> "MXFP8PrequantConfig":
        """Collapse equivalent inherited/explicit W schedules to one key."""

        weight = self.resolved_weight_quant()
        if replace(weight, scale_layout=self.quant.scale_layout) == self.quant:
            weight_layout = (
                None
                if weight.scale_layout == self.quant.scale_layout
                else weight.scale_layout
            )
            return replace(
                self,
                weight_quant=None,
                weight_scale_layout=weight_layout,
            )
        return replace(self, weight_quant=weight, weight_scale_layout=None)

    def rejection(self, problem: MXFP8Problem) -> str | None:
        x_rejection = self.quant.rejection(problem.m, problem.k)
        if x_rejection is not None:
            return f"activation quantizer: {x_rejection}"
        if self.quant_launches not in ("dual", "separate"):
            return "quant_launches must be dual or separate"
        if self.l2_fetch_granularity not in (None, 0, 32, 64, 128):
            return "L2 fetch granularity must be None, 0, 32, 64, or 128"
        weight_config = self.resolved_weight_quant()
        weight_rejection = weight_config.rejection(problem.n, problem.k)
        if weight_rejection is not None:
            return f"weight quantizer: {weight_rejection}"
        expected_layouts = {
            "row_major": ("row_major", "row_major"),
            "mma128": ("mma128", "mma128"),
            "mma64x128": ("mma64", "mma128"),
        }
        expected = expected_layouts.get(self.gemm.scale_layout)
        actual = (self.quant.scale_layout, weight_config.scale_layout)
        if expected is None or actual != expected:
            return (
                f"GEMM scale layout {self.gemm.scale_layout} requires "
                f"quantizer layouts {expected}, got {actual}"
            )
        if self.quant_launches == "dual":
            # The combined kernel shares one instruction/launch schedule and
            # permits only the physical scale layout to differ per operand.
            if replace(weight_config, scale_layout=self.quant.scale_layout) != self.quant:
                return (
                    "dual quantization requires identical X/W schedules except "
                    "for scale_layout"
                )
        return self.gemm.rejection(problem)


DEFAULT_MXFP8_PREQUANT_CONFIG = MXFP8PrequantConfig()
DEFAULT_MXFP8_INFERENCE_CONFIG = MXFP8PrequantConfig(
    quant=MXFP8QuantConfig(),
    gemm=MXFP8GemmConfig(epilogue="direct", store_vec=1),
)

# These are existing kernel families, not relaxed native-layout validators or
# padded BF16 operands. Keep the aligned default unchanged, then try native
# 64-row scales and finally a masked row-major/direct-store schedule. The
# autotuner still explores the complete legal layout/transport space.
_DEFAULT_MXFP8_NATIVE64_CONFIG = replace(
    DEFAULT_MXFP8_PREQUANT_CONFIG,
    quant=replace(DEFAULT_MXFP8_PREQUANT_CONFIG.quant, scale_layout="mma64"),
    weight_scale_layout="mma128",
    gemm=replace(DEFAULT_MXFP8_PREQUANT_CONFIG.gemm, tile_m=64,
                 atom_layout_m=2, stages=1, scale_layout="mma64x128"),
)
_DEFAULT_MXFP8_MASKED_CONFIG = replace(
    DEFAULT_MXFP8_PREQUANT_CONFIG,
    quant=replace(DEFAULT_MXFP8_PREQUANT_CONFIG.quant, scale_layout="row_major"),
    gemm=replace(DEFAULT_MXFP8_PREQUANT_CONFIG.gemm, scale_layout="row_major",
                 scale_role="consumers", epilogue="direct", store_vec=1),
)


def _default_dynamic_prequant_config(problem: MXFP8Problem) -> MXFP8PrequantConfig | None:
    """Shape-compatible seed; one rejected native layout is not family rejection.

    Explicit user configs are never rewritten. No GPU work, cache lookup,
    padding/copy or import of the tuning engine occurs during this decision.
    """
    for candidate in (DEFAULT_MXFP8_PREQUANT_CONFIG,
                      _DEFAULT_MXFP8_NATIVE64_CONFIG,
                      _DEFAULT_MXFP8_MASKED_CONFIG):
        if candidate.rejection(problem) is None:
            return candidate
    return None


_CONFIGS: dict[str, MXFP8FwdConfig] = {}
_FWD_AUTOTUNE_REQUESTS: dict[str, "_FwdAutotuneRequest"] = {}
_FWD_AUTOTUNE_SELECTIONS: dict[tuple[object, ...], str] = {}
_PREQUANT_CONFIGS: dict[str, MXFP8PrequantConfig] = {}
_PREQUANT_AUTOTUNE_REQUESTS: dict[str, "_PrequantAutotuneRequest"] = {}
_PACKED_INFERENCE_AUTOTUNE_REQUESTS: dict[
    str, "_PackedInferenceAutotuneRequest"
] = {}
_PREQUANT_AUTOTUNE_SELECTIONS: dict[tuple[object, ...], str] = {}
_PREQUANT_RUNNERS: BoundedCache[
    tuple[object, ...],
    "_PrequantRunner",
] = BoundedCache(runner_cache_limit("prequant", 8))
_WEIGHT_PREQUANT_RUNNERS: BoundedCache[
    tuple[object, ...], "_WeightPrequantRunner"
] = BoundedCache(runner_cache_limit("weight_prequant", 8))
_PACKED_INFERENCE_SELECTIONS: dict[tuple[object, ...], MXFP8PrequantConfig] = {}


class _InductorPrequantLauncherRegistry(dict[str, object]):
    def __missing__(self, config_key: str) -> object:
        with _CONFIG_LOCK:
            launcher = self.get(config_key)
            if launcher is None:
                launcher = _InductorPrequantLauncher(config_key)
                self[config_key] = launcher
        return launcher


_INDUCTOR_PREQUANT_LAUNCHERS = _InductorPrequantLauncherRegistry()


class _InductorFusedLauncherRegistry(dict[str, object]):
    def __missing__(self, config_key: str) -> object:
        with _CONFIG_LOCK:
            launcher = self.get(config_key)
            if launcher is None:
                launcher = _InductorFusedLauncher(config_key)
                self[config_key] = launcher
        return launcher


_INDUCTOR_FUSED_LAUNCHERS = _InductorFusedLauncherRegistry()
_CONFIG_LOCK = RLock()
_CUDA_RUNTIME: object | None = None
_CURRENT_L2_FETCH_GRANULARITY: int | None = None


def _set_l2_fetch_granularity(value: int) -> int:
    """Set CUDA's process-global L2 fetch limit and return its old value."""

    global _CUDA_RUNTIME, _CURRENT_L2_FETCH_GRANULARITY
    if _CUDA_RUNTIME is None:
        site_packages = Path(torch.__file__).resolve().parent.parent
        candidates = tuple((site_packages / "nvidia").glob("cu*/lib/libcudart.so.*"))
        if not candidates:
            raise RuntimeError("could not locate libcudart for the L2 fetch limit")
        runtime = ctypes.CDLL(str(candidates[0]))
        runtime.cudaDeviceGetLimit.argtypes = [
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_int,
        ]
        runtime.cudaDeviceSetLimit.argtypes = [ctypes.c_int, ctypes.c_size_t]
        _CUDA_RUNTIME = runtime
    runtime = _CUDA_RUNTIME
    previous = ctypes.c_size_t()
    if runtime.cudaDeviceGetLimit(ctypes.byref(previous), 5) != 0:
        raise RuntimeError("cudaDeviceGetLimit(MaxL2FetchGranularity) failed")
    if runtime.cudaDeviceSetLimit(5, value) != 0:
        raise RuntimeError("cudaDeviceSetLimit(MaxL2FetchGranularity) failed")
    _CURRENT_L2_FETCH_GRANULARITY = value
    return int(previous.value)


def _ensure_l2_fetch_granularity(_candidate_value: int | None) -> None:
    """Apply one explicit process-wide L2 policy, never a per-op winner value.

    Calling ``cudaDeviceSetLimit`` between heterogeneous kernels serializes
    the device.  A standalone autotune context cannot price that interaction:
    four individually faster decoder winners caused sixteen limit changes per
    forward and cut end-to-end throughput by more than one third.  Candidate
    values remain available to isolated experiments, which scope and restore
    them directly with ``_set_l2_fetch_granularity``.  Production execution
    changes the process-global limit only when the user selects a single
    graph-wide value via ``RTX_L2_FETCH_GRANULARITY``.
    """

    raw = os.environ.get("RTX_L2_FETCH_GRANULARITY")
    if raw is None:
        return
    try:
        selected = int(raw)
    except ValueError as exc:
        raise RuntimeError(
            "RTX_L2_FETCH_GRANULARITY must be 0, 32, 64, or 128"
        ) from exc
    if selected not in (0, 32, 64, 128):
        raise RuntimeError(
            "RTX_L2_FETCH_GRANULARITY must be 0, 32, 64, or 128"
        )
    if _CURRENT_L2_FETCH_GRANULARITY != selected:
        _set_l2_fetch_granularity(selected)


@dataclass(slots=True)
class _PrequantRunner:
    quant_launches: str
    quant_x: object
    quant_w: object | None
    gemm: object
    qx: torch.Tensor
    qw: torch.Tensor
    sx: torch.Tensor
    sw: torch.Tensor
    l2_fetch_granularity: int | None

    def __call__(self, x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> None:
        _ensure_l2_fetch_granularity(self.l2_fetch_granularity)
        if self.quant_launches == "dual":
            self.quant_x(x, weight, self.qx, self.qw, self.sx, self.sw)
        else:
            self.quant_x(x, self.qx, self.sx)
            assert self.quant_w is not None
            self.quant_w(weight, self.qw, self.sw)
        self.gemm(self.qx, self.qw, self.sx, self.sw, out)


@dataclass(slots=True)
class _WeightPrequantRunner:
    quant_x: object
    gemm: object
    qx: torch.Tensor
    sx: torch.Tensor
    l2_fetch_granularity: int | None

    def __call__(
        self,
        x: torch.Tensor,
        weight: MXFP8Tensor,
        out: torch.Tensor,
    ) -> None:
        self.launch_raw(
            x,
            mxfp8_qdata_2d(weight),
            mxfp8_scales_for_kernel(weight),
            out,
        )

    def launch_raw(
        self,
        x: torch.Tensor,
        weight_data: torch.Tensor,
        weight_scales: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        _ensure_l2_fetch_granularity(self.l2_fetch_granularity)
        self.quant_x(x, self.qx, self.sx)
        self.gemm(
            self.qx,
            weight_data,
            self.sx,
            weight_scales,
            out,
        )


@dataclass(frozen=True, slots=True)
class _PrequantAutotuneRequest:
    mode: AutotuneMode
    policy: object | None
    cache_dir: str | None
    initial: MXFP8PrequantConfig
    select_preparation: bool = False


@dataclass(frozen=True, slots=True)
class _FwdAutotuneRequest:
    mode: AutotuneMode
    policy: object | None
    cache_dir: str | None


@dataclass(frozen=True, slots=True)
class _PackedInferenceAutotuneRequest:
    mode: AutotuneMode
    policy: object | None
    cache_dir: str | None


@torch.compiler.assume_constant_result
def _intern_config(config: MXFP8FwdConfig) -> str:
    payload = json.dumps(asdict(config), sort_keys=True, separators=(",", ":"))
    key = f"fwd-v{MXFP8_FRONTEND_REVISION}:{payload}"
    with _CONFIG_LOCK:
        _CONFIGS[key] = config
    return key


@torch.compiler.assume_constant_result
def _intern_fwd_autotune_request(
    mode: AutotuneMode,
    policy: object | None,
    cache_dir: Path | str | None,
) -> str:
    payload = {
        "mode": mode,
        "policy": None if policy is None else asdict(policy),
        "cache_dir": None if cache_dir is None else str(Path(cache_dir).expanduser()),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    key = (
        f"fwd-autotune:v{MXFP8_FRONTEND_REVISION}:"
        + hashlib.sha256(encoded.encode()).hexdigest()[:24]
    )
    with _CONFIG_LOCK:
        _FWD_AUTOTUNE_REQUESTS[key] = _FwdAutotuneRequest(
            mode, policy, payload["cache_dir"]
        )
    return key


@torch.compiler.assume_constant_result
def _intern_prequant_config(config: MXFP8PrequantConfig) -> str:
    config = config.normalized()
    payload = json.dumps(asdict(config), sort_keys=True, separators=(",", ":"))
    key = f"prequant-v{MXFP8_FRONTEND_REVISION}:{payload}"
    with _CONFIG_LOCK:
        _PREQUANT_CONFIGS[key] = config
    return key


@torch.compiler.assume_constant_result
def _intern_prequant_autotune_request(
    mode: AutotuneMode,
    policy: object | None,
    cache_dir: Path | str | None,
    initial: MXFP8PrequantConfig,
    select_preparation: bool = False,
) -> str:
    policy_value = None if policy is None else asdict(policy)
    payload = {
        "mode": mode,
        "policy": policy_value,
        "cache_dir": None if cache_dir is None else str(Path(cache_dir).expanduser()),
        "initial": asdict(initial),
        "select_preparation": select_preparation,
    }
    digest = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    key = (
        f"autotune:v{MXFP8_FRONTEND_REVISION}:"
        + hashlib.sha256(digest.encode()).hexdigest()[:24]
    )
    with _CONFIG_LOCK:
        _PREQUANT_AUTOTUNE_REQUESTS[key] = _PrequantAutotuneRequest(
            mode=mode,
            policy=policy,
            cache_dir=payload["cache_dir"],
            initial=initial,
            select_preparation=select_preparation,
        )
    return key


@torch.compiler.assume_constant_result
def _intern_packed_inference_autotune_request(
    mode: AutotuneMode,
    policy: object | None,
    cache_dir: Path | str | None,
) -> str:
    policy_value = None if policy is None else asdict(policy)
    payload = {
        "mode": mode,
        "policy": policy_value,
        "cache_dir": None if cache_dir is None else str(Path(cache_dir).expanduser()),
    }
    digest = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    key = (
        f"packed-autotune:v{MXFP8_FRONTEND_REVISION}:"
        + hashlib.sha256(digest.encode()).hexdigest()[:24]
    )
    with _CONFIG_LOCK:
        _PACKED_INFERENCE_AUTOTUNE_REQUESTS[key] = (
            _PackedInferenceAutotuneRequest(
                mode=mode,
                policy=policy,
                cache_dir=payload["cache_dir"],
            )
        )
    return key


_DEFAULT_MXFP8_PREQUANT_KEY = _intern_prequant_config(
    DEFAULT_MXFP8_PREQUANT_CONFIG
)


def _check_inputs(x: torch.Tensor, weight: torch.Tensor) -> None:
    if x.device.type != "cuda" or weight.device.type != "cuda":
        raise ValueError("MXFP8Linear only accepts CUDA tensors")
    if x.dtype is not torch.bfloat16 or weight.dtype is not torch.bfloat16:
        raise TypeError(
            "MXFP8Linear quantizes BF16 activations and weights in-kernel; "
            f"got x={x.dtype}, weight={weight.dtype}"
        )
    if x.ndim != 2 or weight.ndim != 2:
        raise ValueError(
            f"internal MXFP8 op expects 2D tensors, got {x.shape=} and {weight.shape=}"
        )
    if x.shape[1] != weight.shape[1]:
        raise ValueError(
            f"in_features mismatch: activation K={x.shape[1]}, weight K={weight.shape[1]}"
        )


@torch.library.custom_op(
    "rtx::mxfp8_linear_fwd",
    mutates_args=(),
    device_types="cuda",
)
def _mxfp8_linear_fwd_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
) -> torch.Tensor:
    return _launch_fused(x, weight, config_key)


def _resolve_fused_launcher(
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
) -> tuple[object, MXFP8Problem]:
    _check_inputs(x, weight)
    problem = MXFP8Problem(
        m=int(x.shape[0]),
        n=int(weight.shape[0]),
        k=int(x.shape[1]),
    )
    request = _FWD_AUTOTUNE_REQUESTS.get(config_key)
    if request is not None:
        selection_key = (
            config_key,
            x.device.index,
            problem.m,
            problem.n,
            problem.k,
        )
        selected_key = _FWD_AUTOTUNE_SELECTIONS.get(selection_key)
        if selected_key is None:
            selected = _resolve_fwd_config(
                x,
                weight,
                config=None,
                autotune=request.mode,
                tuning_policy=request.policy,
                cache_dir=request.cache_dir,
                defer_compiler_trace=False,
            )
            selected_key = _intern_config(selected)
            _FWD_AUTOTUNE_SELECTIONS[selection_key] = selected_key
        config_key = selected_key
    try:
        config = _CONFIGS[config_key]
    except KeyError as exc:
        raise RuntimeError("unknown MXFP8 configuration key") from exc
    rejection = config.implementation_rejection(problem)
    if rejection is not None:
        raise RuntimeError(f"MXFP8 configuration cannot run this problem: {rejection}")

    major, _minor = torch.cuda.get_device_capability(x.device)
    if major != 12:
        raise RuntimeError(
            "native RTX MXFP8 kernel requires an SM120/SM121 GPU; "
            f"got compute capability {torch.cuda.get_device_capability(x.device)}"
        )

    return compile_mxfp8_fwd(problem, config), problem


def _launch_fused_out(
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
    out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Eager/out-variant path; the Inductor launcher skips all preparation."""

    x_c = x if x.is_contiguous() else x.contiguous()
    weight_c = weight if weight.is_contiguous() else weight.contiguous()
    launcher, problem = _resolve_fused_launcher(x_c, weight_c, config_key)
    if out.shape != (problem.m, problem.n) or out.dtype is not torch.bfloat16:
        raise ValueError(
            "MXFP8 output must be contiguous BF16 with shape "
            f"({problem.m}, {problem.n}); got {tuple(out.shape)} {out.dtype}"
        )
    if not out.is_contiguous() or out.device != x.device:
        raise ValueError("MXFP8 output must be contiguous and on the input device")
    launcher(x_c, weight_c, out)
    return x_c, weight_c


def _launch_fused(
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
) -> torch.Tensor:
    _check_inputs(x, weight)

    out = torch.empty(
        (x.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=x.device
    )
    x_c, weight_c = _launch_fused_out(x, weight, config_key, out)
    # TVM-FFI launches asynchronously.  Keep all inputs alive until the result
    # tensor is released, matching the existing project kernel convention.
    out._base_inputs = (x_c, weight_c)
    return out


class _InductorFusedLauncher:
    """Shape/config-bound fused launcher used by generated wrappers."""

    def __init__(self, config_key: str) -> None:
        self.config_key = config_key
        self.runners: BoundedCache[tuple[object, ...], object] = BoundedCache(
            runner_cache_limit("inductor_fused", 8)
        )

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        *,
        out: torch.Tensor,
    ) -> None:
        stream_id = int(torch._C._cuda_getCurrentRawStream(x.device.index))
        key = (
            x.device.index,
            stream_id,
            int(x.shape[0]),
            int(weight.shape[0]),
            int(x.shape[1]),
        )
        launcher = self.runners.get(key)
        if launcher is None:
            with _CONFIG_LOCK:
                launcher = self.runners.get(key)
                if launcher is None:
                    launcher, _problem = _resolve_fused_launcher(
                        x, weight, self.config_key
                    )
                    self.runners[key] = launcher
        launcher(x, weight, out)


@_mxfp8_linear_fwd_op.register_fake
def _mxfp8_linear_fwd_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
) -> torch.Tensor:
    return torch.empty(
        (x.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=x.device
    )


_FUSED_LIBRARY = torch.library.Library("rtx", "FRAGMENT")
_FUSED_LIBRARY.define(
    "mxfp8_linear_fwd_out("
    "Tensor x, Tensor weight, str config_key, Tensor(a!) out) -> ()"
)


@torch.library.impl("rtx::mxfp8_linear_fwd_out", "cuda")
def _mxfp8_linear_fwd_out_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
    out: torch.Tensor,
) -> None:
    x_c, weight_c = _launch_fused_out(x, weight, config_key, out)
    out._base_inputs = (x_c, weight_c)


@torch.library.register_fake("rtx::mxfp8_linear_fwd_out")
def _mxfp8_linear_fwd_out_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
    out: torch.Tensor,
) -> None:
    return None


register_out_variant(
    torch.ops.rtx.mxfp8_linear_fwd.default,
    torch.ops.rtx.mxfp8_linear_fwd_out.default,
)


def _register_fused_inductor_lowering() -> None:
    from torch._inductor import ir
    from torch._inductor.lowering import register_lowering

    # Generated wrappers import torch already. Binding the immutable config
    # key in this lookup removes the dispatcher and allocation-bearing Python
    # custom-op implementation from the steady-state path.
    torch._rtx_mxfp8_fused_launchers = _INDUCTOR_FUSED_LAUNCHERS

    @register_lowering(
        torch.ops.rtx.mxfp8_linear_fwd.default,
        type_promotion_kind=None,
    )
    def lower_fused(x, weight, config_key):
        inputs = [
            ir.ExternKernel.require_contiguous(
                ir.ExternKernel.realize_input(value)
            )
            for value in (x, weight)
        ]
        m = x.get_size()[0]
        n = weight.get_size()[0]
        return ir.TensorBox.create(
            ir.ExternKernelOut(
                layout=ir.FixedLayout(
                    device=x.get_device(),
                    dtype=torch.bfloat16,
                    size=[m, n],
                    stride=[n, 1],
                ),
                inputs=inputs,
                python_kernel_name=(
                    f"torch._rtx_mxfp8_fused_launchers[{config_key!r}]"
                ),
            )
        )


_register_fused_inductor_lowering()


def _allocate_scales(
    rows: int,
    k: int,
    scale_layout: str,
    device: torch.device,
) -> torch.Tensor:
    storage_k = (k + 31) // 32 * 32
    if scale_layout == "row_major":
        return torch.empty(
            rows, storage_k // 32, dtype=torch.float8_e8m0fnu, device=device
        )
    tile_rows = 64 if scale_layout == "mma64" else 128
    return torch.empty(
        rows // tile_rows,
        k // 128,
        512,
        dtype=torch.float8_e8m0fnu,
        device=device,
    )


def quantize_mxfp8(
    tensor: torch.Tensor,
    *,
    config: MXFP8QuantConfig | None = None,
) -> MXFP8Tensor:
    """Prequantize BF16 once and return TorchAO's canonical ``MXTensor``."""

    if tensor.ndim < 1:
        raise ValueError("MXFP8 quantization requires at least one dimension")
    if tensor.device.type != "cuda":
        raise ValueError("MXFP8 quantization requires a CUDA tensor")
    if tensor.dtype is not torch.bfloat16:
        raise TypeError(f"MXFP8 quantization requires BF16, got {tensor.dtype}")
    leading_shape = tuple(int(value) for value in tensor.shape)
    source = tensor.reshape(-1, tensor.shape[-1])
    source = source if source.is_contiguous() else source.contiguous()
    selected = config or MXFP8QuantConfig()
    rejection = selected.rejection(int(source.shape[0]), int(source.shape[1]))
    if rejection is not None:
        raise RuntimeError(f"MXFP8 operand cannot be quantized: {rejection}")
    major, minor = torch.cuda.get_device_capability(tensor.device)
    if major != 12:
        raise RuntimeError(
            "native RTX MXFP8 quantization requires SM120/SM121; "
            f"got {(major, minor)}"
        )
    storage_k = (int(source.shape[1]) + 31) // 32 * 32
    data = torch.empty(
        (int(source.shape[0]), storage_k),
        dtype=torch.float8_e4m3fn,
        device=source.device,
    )
    scales = _allocate_scales(
        int(source.shape[0]),
        int(source.shape[1]),
        selected.scale_layout,
        source.device,
    )
    launcher = compile_mxfp8_quant(
        int(source.shape[0]), int(source.shape[1]), selected
    )
    launcher(source, data, scales)
    # CuTe/TVM-FFI launches asynchronously. Preserve the BF16 source until
    # both materialized outputs have become ready on the launch stream.
    data._base_inputs = (source,)
    scales._base_inputs = (source,)
    return make_mxfp8_tensor(
        data, scales, leading_shape, selected.scale_layout
    )


def _prequant_source_alignment(*tensors: torch.Tensor) -> int:
    """Metadata-only specialization for contiguous views with a storage offset."""
    pointers = [tensor.data_ptr() for tensor in tensors]
    alignment = 16
    while alignment > 2 and any(pointer % alignment for pointer in pointers):
        alignment //= 2
    if any(pointer % alignment for pointer in pointers):
        raise ValueError('BF16 quantization requires at least two-byte source alignment')
    return alignment


def _fwd_measurement_variant(policy):
    # Historical and coordinate-descent winners measured host submissions.
    if getattr(policy, "forward_measurement_mode", "host") == "cuda_graph":
        return "measurement_cuda_graph_v1"
    return "default"


@persistent_scratch
def _build_prequant_runner(
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
):
    problem = MXFP8Problem(
        m=int(x.shape[0]), n=int(weight.shape[0]), k=int(x.shape[1])
    )
    request = _PREQUANT_AUTOTUNE_REQUESTS.get(config_key)
    if request is not None:
        from .autotune.preparation import preparation_selection_enabled
        if (request.select_preparation and request.mode == "balanced"
                and preparation_selection_enabled(request.policy)):
            from .autotune.preparation_runtime import select_forward_runner

            return select_forward_runner(x, weight, request)
        selection_key = (
            config_key,
            x.device.index,
            problem.m,
            problem.n,
            problem.k,
        )
        selected_key = _PREQUANT_AUTOTUNE_SELECTIONS.get(selection_key)
        if selected_key is None:
            from .autotune.winners import (
                load_runtime_winner,
                runtime_winner_key,
                runtime_tuning_lock,
                save_runtime_winner,
            )
            from .prequant_autotune import (
                load_cached_mxfp8_prequant_config,
                prequant_config_from_dict,
                prequant_config_to_dict,
                tune_mxfp8_prequant,
            )

            winner_key = runtime_winner_key(
                "mxfp8_prequant_fwd", problem, device=x.device,
                variant=_fwd_measurement_variant(request.policy),
            )
            selected = load_runtime_winner(
                winner_key,
                prequant_config_from_dict,
                root=request.cache_dir,
                tuning_policy=request.policy if request.mode == 'balanced' else None,
                rejection=lambda candidate: candidate.rejection(problem),
            )
            if selected is not None:
                pass
            elif request.mode in ("balanced", "coordinate"):
                with runtime_tuning_lock(winner_key, root=request.cache_dir):
                    selected = load_runtime_winner(
                        winner_key,
                        prequant_config_from_dict,
                        root=request.cache_dir,
                        tuning_policy=request.policy if request.mode == 'balanced' else None,
                        rejection=lambda candidate: candidate.rejection(problem),
                    )
                    if selected is None:
                        policy = request.policy
                        if request.mode == "balanced" and policy is None:
                            from .autotune.runtime import (
                                balanced_effort_policy,
                            )

                            policy = balanced_effort_policy()
                        from .autotune.runtime import run_runtime_tuner
                        result = run_runtime_tuner(tune_mxfp8_prequant,
                            x,
                            weight,
                            policy=policy,
                            initial=request.initial,
                            cache_dir=request.cache_dir,
                            progress=print,
                        )
                        selected = result.config
                        serialized = prequant_config_to_dict(selected)
                        save_runtime_winner(
                            winner_key,
                            serialized,
                            config_id=hashlib.sha256(
                                json.dumps(serialized, sort_keys=True).encode()
                            ).hexdigest()[:20],
                            root=request.cache_dir,
                            median_ms=result.median_ms,
                            tuning_evidence=result.tuning_evidence,
                            metadata={"source": "runtime_tuner"},
                        )
            elif _fwd_measurement_variant(request.policy) == "default":
                selected = load_cached_mxfp8_prequant_config(
                    problem,
                    device=x.device,
                    cache_dir=request.cache_dir,
                )
            selected_key = _intern_prequant_config(selected or request.initial)
            _PREQUANT_AUTOTUNE_SELECTIONS[selection_key] = selected_key
        return _build_prequant_runner(x, weight, selected_key)
    try:
        config = _PREQUANT_CONFIGS[config_key]
    except KeyError as exc:
        raise RuntimeError("unknown MXFP8 prequant configuration key") from exc
    rejection = config.rejection(problem)
    if rejection is not None:
        raise RuntimeError(f"prequant MXFP8 cannot run this problem: {rejection}")
    _ensure_l2_fetch_granularity(config.l2_fetch_granularity)
    major, _minor = torch.cuda.get_device_capability(x.device)
    if major != 12:
        raise RuntimeError(
            "native RTX MXFP8 kernel requires an SM120/SM121 GPU; "
            f"got compute capability {torch.cuda.get_device_capability(x.device)}"
        )
    storage_problem = MXFP8Problem(problem.m, problem.n, problem.storage_k)
    qx = torch.empty(
        (problem.m, problem.storage_k),
        dtype=torch.float8_e4m3fn,
        device=x.device,
    )
    qw = torch.empty(
        (problem.n, problem.storage_k),
        dtype=torch.float8_e4m3fn,
        device=x.device,
    )
    weight_config = config.resolved_weight_quant()
    source_alignment = _prequant_source_alignment(x, weight)
    weight_scale_layout = weight_config.scale_layout
    sx = _allocate_scales(
        x.shape[0], x.shape[1], config.quant.scale_layout, x.device
    )
    sw = _allocate_scales(
        weight.shape[0], weight.shape[1], weight_scale_layout, x.device
    )
    if config.quant_launches == "dual":
        quant_x = compile_mxfp8_dual_quant(
            problem.m,
            problem.n,
            problem.k,
            config.quant,
            weight_scale_layout=weight_scale_layout,
            source_alignment=source_alignment,
        )
        quant_w = None
    else:
        quant_x = compile_mxfp8_quant(problem.m, problem.k, config.quant,
                                     source_alignment=source_alignment)
        quant_w = compile_mxfp8_quant(problem.n, problem.k, weight_config,
                                     source_alignment=source_alignment)
    gemm = compile_mxfp8_gemm(storage_problem, config.gemm)
    return _PrequantRunner(
        config.quant_launches,
        quant_x,
        quant_w,
        gemm,
        qx,
        qw,
        sx,
        sw,
        config.l2_fetch_granularity,
    )


def _launch_prequant_out(
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
    out: torch.Tensor,
) -> None:
    x_c = x if x.is_contiguous() else x.contiguous()
    weight_c = weight if weight.is_contiguous() else weight.contiguous()
    stream = torch.cuda.current_stream(x.device)
    runner_key = (
        x.device.index,
        int(stream.cuda_stream),
        int(x_c.shape[0]),
        int(x_c.shape[1]),
        int(weight_c.shape[0]),
        config_key,
        _prequant_source_alignment(x_c, weight_c),
    )
    runner = _PREQUANT_RUNNERS.get(runner_key)
    if runner is None:
        with _CONFIG_LOCK:
            runner = _PREQUANT_RUNNERS.get(runner_key)
            if runner is None:
                runner = _build_prequant_runner(x_c, weight_c, config_key)
                _PREQUANT_RUNNERS[runner_key] = runner
    runner(x_c, weight_c, out)


class _InductorPrequantLauncher:
    """Shape/config-bound hot path used by generated Inductor wrappers."""

    def __init__(self, config_key: str) -> None:
        self.config_key = config_key
        self.runners: BoundedCache[
            tuple[int | None, int, int, int, int, int], tuple
        ] = BoundedCache(runner_cache_limit("inductor_prequant", 8))

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        *,
        out: torch.Tensor,
    ) -> None:
        stream_id = int(torch._C._cuda_getCurrentRawStream(x.device.index))
        key = (
            x.device.index,
            stream_id,
            int(x.shape[0]),
            int(x.shape[1]),
            int(weight.shape[0]),
            _prequant_source_alignment(x, weight),
        )
        runner = self.runners.get(key)
        if runner is None:
            with _CONFIG_LOCK:
                runner = self.runners.get(key)
                if runner is None:
                    runner = _build_prequant_runner(
                        x, weight, self.config_key
                    )
                    self.runners[key] = runner
        runner(x, weight, out)


def _inductor_prequant_launcher_name(config_key: str) -> str:
    # Generated wrappers may be loaded from Inductor's on-disk cache without
    # executing this lowering again. The registry's __missing__ constructs the
    # shape/config launcher lazily in that process.
    return f"torch._rtx_mxfp8_prequant_launchers[{config_key!r}]"


@torch.library.custom_op(
    "rtx::mxfp8_linear_prequant",
    mutates_args=(),
    device_types="cuda",
)
def _mxfp8_linear_prequant_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
) -> torch.Tensor:
    out = torch.empty(
        (x.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=x.device
    )
    _launch_prequant_out(x, weight, config_key, out)
    return out


@_mxfp8_linear_prequant_op.register_fake
def _mxfp8_linear_prequant_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
) -> torch.Tensor:
    return torch.empty(
        (x.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=x.device
    )


_PREQUANT_LIBRARY = torch.library.Library("rtx", "FRAGMENT")
_PREQUANT_LIBRARY.define(
    "mxfp8_linear_prequant_out("
    "Tensor x, Tensor weight, str config_key, Tensor(a!) out) -> ()"
)


@torch.library.impl("rtx::mxfp8_linear_prequant_out", "cuda")
def _mxfp8_linear_prequant_out_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
    out: torch.Tensor,
) -> None:
    _launch_prequant_out(x, weight, config_key, out)


@torch.library.register_fake("rtx::mxfp8_linear_prequant_out")
def _mxfp8_linear_prequant_out_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
    out: torch.Tensor,
) -> None:
    return None


register_out_variant(
    torch.ops.rtx.mxfp8_linear_prequant.default,
    torch.ops.rtx.mxfp8_linear_prequant_out.default,
)


def _register_prequant_inductor_lowering() -> None:
    from torch._inductor import ir
    from torch._inductor.lowering import register_lowering

    # Generated Python wrappers always import ``torch``.  Publishing this
    # narrow launcher there avoids a dispatcher round trip on every call.
    torch._rtx_mxfp8_prequant_launchers = _INDUCTOR_PREQUANT_LAUNCHERS

    @register_lowering(
        torch.ops.rtx.mxfp8_linear_prequant.default,
        type_promotion_kind=None,
    )
    def lower_prequant(x, weight, config_key):
        x_input = ir.ExternKernel.require_contiguous(
            ir.ExternKernel.realize_input(x)
        )
        weight_input = ir.ExternKernel.require_contiguous(
            ir.ExternKernel.realize_input(weight)
        )
        m = x.get_size()[0]
        n = weight.get_size()[0]
        result = ir.ExternKernelOut(
            layout=ir.FixedLayout(
                device=x.get_device(),
                dtype=torch.bfloat16,
                size=[m, n],
                stride=[n, 1],
            ),
            inputs=[x_input, weight_input],
            python_kernel_name=_inductor_prequant_launcher_name(config_key),
        )
        return ir.TensorBox.create(result)


_register_prequant_inductor_lowering()


def _run_prequant(
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
) -> torch.Tensor:
    return _mxfp8_linear_prequant_op(x, weight, config_key)


def _packed_weight_from_tensors(
    data: torch.Tensor,
    scales: torch.Tensor,
    n: int,
    k: int,
    scale_layout: str,
) -> MXFP8Tensor:
    return make_mxfp8_tensor(
        data, scales, (n, k), scale_layout  # type: ignore[arg-type]
    )


def _validate_packed_linear_operands(
    x: MXFP8Tensor,
    weight: MXFP8Tensor,
) -> MXFP8Problem:
    validate_mxfp8_tensor(x)
    validate_mxfp8_tensor(weight)
    if (
        mxfp8_orientation(x) != "row_major"
        or mxfp8_orientation(weight) != "row_major"
    ):
        raise ValueError("public packed linear operands must be row-major logical views")
    m, k = mxfp8_matrix_shape(x)
    n, weight_k = mxfp8_matrix_shape(weight)
    if k != weight_k:
        raise ValueError(f"packed linear K mismatch: X={k}, W={weight_k}")
    expected_storage_k = MXFP8Problem(m, n, k).storage_k
    x_storage_k = int(x.qdata.shape[-1])
    weight_storage_k = int(weight.qdata.shape[-1])
    if x_storage_k != expected_storage_k or weight_storage_k != expected_storage_k:
        raise ValueError(
            "packed linear operands must use the minimal common block-aligned "
            f"storage K={expected_storage_k}; got X={x_storage_k}, "
            f"W={weight_storage_k}"
        )
    if x.device != weight.device:
        raise ValueError("packed X and W must be on one CUDA device")
    if x.device.type != "cuda":
        raise ValueError("packed MXFP8 execution requires CUDA operands")
    return MXFP8Problem(m, n, k)


def _packed_gemm_config(
    problem: MXFP8Problem,
    x_layout: str,
    weight_layout: str,
    config_key: str,
) -> MXFP8PrequantConfig:
    try:
        config = _PREQUANT_CONFIGS[config_key]
    except KeyError as exc:
        raise RuntimeError("unknown MXFP8 inference configuration key") from exc
    expected = {
        "row_major": ("row_major", "row_major"),
        "mma128": ("mma128", "mma128"),
        "mma64x128": ("mma64", "mma128"),
    }.get(config.gemm.scale_layout)
    if expected != (x_layout, weight_layout):
        raise RuntimeError(
            f"packed layouts {(x_layout, weight_layout)} are incompatible with "
            f"GEMM layout {config.gemm.scale_layout}"
        )
    rejection = config.gemm.rejection(problem)
    if rejection is not None:
        raise RuntimeError(f"packed MXFP8 GEMM cannot run: {rejection}")
    return config


@persistent_scratch
def _build_weight_prequant_runner(problem, storage_problem, config, device):
    return _WeightPrequantRunner(
        quant_x=compile_mxfp8_quant(problem.m,problem.k,config.quant),
        gemm=compile_mxfp8_gemm(storage_problem,config.gemm),
        qx=torch.empty((problem.m,storage_problem.k),dtype=torch.float8_e4m3fn,device=device),
        sx=_allocate_scales(problem.m,problem.k,config.quant.scale_layout,device),
        l2_fetch_granularity=config.l2_fetch_granularity)


def _launch_weight_prequant_out(
    x: torch.Tensor,
    weight: MXFP8Tensor,
    config_key: str,
    out: torch.Tensor,
) -> None:
    if x.ndim != 2:
        raise ValueError("internal dynamic-X/prequant-W op expects 2D X")
    if x.device.type != "cuda" or x.dtype is not torch.bfloat16:
        raise TypeError("dynamic-X/prequant-W MXFP8 expects CUDA BF16 X")
    n, k = mxfp8_matrix_shape(weight)
    weight_layout = mxfp8_scale_layout(weight)
    if x.shape[1] != k or x.device != weight.device:
        raise ValueError("dynamic X and packed W have incompatible shape/device")
    x_c = x if x.is_contiguous() else x.contiguous()
    problem = MXFP8Problem(int(x_c.shape[0]), n, k)
    if int(weight.qdata.shape[-1]) != problem.storage_k:
        raise ValueError(
            "packed MXFP8 weight storage does not match logical K padding: "
            f"expected {problem.storage_k}, got {weight.qdata.shape[-1]}"
        )
    storage_problem = MXFP8Problem(problem.m, problem.n, int(weight.qdata.shape[-1]))
    config_key = _resolve_packed_inference_request(
        problem, weight, x=None, config_key=config_key
    )
    try:
        requested = _PREQUANT_CONFIGS[config_key]
    except KeyError as exc:
        raise RuntimeError("unknown MXFP8 inference configuration key") from exc
    config = _packed_gemm_config(
        problem,
        requested.quant.scale_layout,
        weight_layout,
        config_key,
    )
    rejection = config.quant.rejection(problem.m, problem.k)
    if rejection is not None:
        raise RuntimeError(f"activation quantizer cannot run: {rejection}")
    stream = torch.cuda.current_stream(x.device)
    runner_key = (
        x.device.index,
        int(stream.cuda_stream),
        problem.m,
        problem.n,
        problem.k,
        weight_layout,
        config_key,
    )
    runner = _WEIGHT_PREQUANT_RUNNERS.get(runner_key)
    if runner is None:
        with _CONFIG_LOCK:
            runner = _WEIGHT_PREQUANT_RUNNERS.get(runner_key)
            if runner is None:
                _ensure_l2_fetch_granularity(config.l2_fetch_granularity)
                runner = _build_weight_prequant_runner(problem,storage_problem,config,x.device)
                _WEIGHT_PREQUANT_RUNNERS[runner_key] = runner
    runner(x_c, weight, out)


@torch.library.custom_op(
    "rtx::mxfp8_linear_dynamic_x_prequant_w",
    mutates_args=(),
    device_types="cuda",
)
def _mxfp8_linear_dynamic_x_prequant_w_op(
    x: torch.Tensor,
    weight_data: torch.Tensor,
    weight_scales: torch.Tensor,
    n: int,
    k: int,
    weight_scale_layout: str,
    config_key: str,
) -> torch.Tensor:
    weight = _packed_weight_from_tensors(
        weight_data, weight_scales, n, k, weight_scale_layout
    )
    out = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
    _launch_weight_prequant_out(x, weight, config_key, out)
    out._base_inputs = (x, weight_data, weight_scales)
    return out


@_mxfp8_linear_dynamic_x_prequant_w_op.register_fake
def _mxfp8_linear_dynamic_x_prequant_w_fake(
    x: torch.Tensor,
    weight_data: torch.Tensor,
    weight_scales: torch.Tensor,
    n: int,
    k: int,
    weight_scale_layout: str,
    config_key: str,
) -> torch.Tensor:
    return torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)


@torch.library.custom_op(
    "rtx::mxfp8_linear_prequantized",
    mutates_args=(),
    device_types="cuda",
)
def _mxfp8_linear_prequantized_op(
    x_data: torch.Tensor,
    weight_data: torch.Tensor,
    x_scales: torch.Tensor,
    weight_scales: torch.Tensor,
    m: int,
    n: int,
    k: int,
    x_scale_layout: str,
    weight_scale_layout: str,
    config_key: str,
) -> torch.Tensor:
    x = _packed_weight_from_tensors(x_data, x_scales, m, k, x_scale_layout)
    weight = _packed_weight_from_tensors(
        weight_data, weight_scales, n, k, weight_scale_layout
    )
    problem = _validate_packed_linear_operands(x, weight)
    config_key = _resolve_packed_inference_request(
        problem, weight, x=x, config_key=config_key
    )
    config = _packed_gemm_config(
        problem,
        mxfp8_scale_layout(x),
        mxfp8_scale_layout(weight),
        config_key,
    )
    _ensure_l2_fetch_granularity(config.l2_fetch_granularity)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    launcher = compile_mxfp8_gemm(
        MXFP8Problem(problem.m, problem.n, int(x_data.shape[-1])),
        config.gemm,
    )
    launcher(
        mxfp8_qdata_2d(x),
        mxfp8_qdata_2d(weight),
        mxfp8_scales_for_kernel(x),
        mxfp8_scales_for_kernel(weight),
        out,
    )
    out._base_inputs = (x_data, weight_data, x_scales, weight_scales)
    return out


@_mxfp8_linear_prequantized_op.register_fake
def _mxfp8_linear_prequantized_fake(
    x_data: torch.Tensor,
    weight_data: torch.Tensor,
    x_scales: torch.Tensor,
    weight_scales: torch.Tensor,
    m: int,
    n: int,
    k: int,
    x_scale_layout: str,
    weight_scale_layout: str,
    config_key: str,
) -> torch.Tensor:
    return torch.empty((m, n), dtype=torch.bfloat16, device=x_data.device)


class _InductorWeightPrequantLauncher:
    """Launch-only dynamic-X/prequantized-W generated-wrapper entry."""

    def __init__(
        self,
        config_key: str,
        n: int,
        k: int,
        weight_scale_layout: str,
    ) -> None:
        self.config_key = config_key
        self.n = n
        self.k = k
        self.weight_scale_layout = weight_scale_layout
        self.runners: BoundedCache[tuple[object, ...], _WeightPrequantRunner] = (
            BoundedCache(runner_cache_limit("inductor_weight_prequant", 8))
        )

    def __call__(
        self,
        x: torch.Tensor,
        weight_data: torch.Tensor,
        weight_scales: torch.Tensor,
        *,
        out: torch.Tensor,
    ) -> None:
        stream_id = int(torch._C._cuda_getCurrentRawStream(x.device.index))
        key = (
            x.device.index,
            stream_id,
            int(x.shape[0]),
            int(x.shape[1]),
            int(weight_data.shape[0]),
        )
        runner = self.runners.get(key)
        if runner is None:
            with _CONFIG_LOCK:
                runner = self.runners.get(key)
                if runner is None:
                    weight = _packed_weight_from_tensors(
                        weight_data,
                        weight_scales,
                        self.n,
                        self.k,
                        self.weight_scale_layout,
                    )
                    problem = MXFP8Problem(int(x.shape[0]), self.n, self.k)
                    storage_problem = MXFP8Problem(
                        problem.m, problem.n, int(weight_data.shape[-1])
                    )
                    resolved_key = _resolve_packed_inference_request(
                        problem,
                        weight,
                        x=None,
                        config_key=self.config_key,
                    )
                    requested = _PREQUANT_CONFIGS[resolved_key]
                    config = _packed_gemm_config(
                        problem,
                        requested.quant.scale_layout,
                        self.weight_scale_layout,
                        resolved_key,
                    )
                    rejection = config.quant.rejection(problem.m, problem.k)
                    if rejection is not None:
                        raise RuntimeError(
                            f"activation quantizer cannot run: {rejection}"
                        )
                    runner = _build_weight_prequant_runner(problem,storage_problem,config,x.device)
                    self.runners[key] = runner
        runner.launch_raw(x, weight_data, weight_scales, out)


class _InductorWeightPrequantRegistry(dict[tuple[object, ...], object]):
    def __missing__(self, key: tuple[object, ...]) -> object:
        config_key, n, k, weight_scale_layout = key
        launcher = _InductorWeightPrequantLauncher(
            str(config_key), int(n), int(k), str(weight_scale_layout)
        )
        with _CONFIG_LOCK:
            existing = self.get(key)
            if existing is not None:
                return existing
            self[key] = launcher
        return launcher


_INDUCTOR_WEIGHT_PREQUANT_LAUNCHERS = _InductorWeightPrequantRegistry()


class _InductorFullyPrequantLauncher:
    """Launch-only fully prequantized generated-wrapper entry."""

    def __init__(
        self,
        config_key: str,
        m: int,
        n: int,
        k: int,
        x_scale_layout: str,
        weight_scale_layout: str,
    ) -> None:
        self.config_key = config_key
        self.problem = MXFP8Problem(m, n, k)
        self.x_scale_layout = x_scale_layout
        self.weight_scale_layout = weight_scale_layout
        self.runners: BoundedCache[tuple[object, ...], tuple[object, int | None]] = (
            BoundedCache(runner_cache_limit("inductor_fully_prequant", 8))
        )

    def __call__(
        self,
        x_data: torch.Tensor,
        weight_data: torch.Tensor,
        x_scales: torch.Tensor,
        weight_scales: torch.Tensor,
        *,
        out: torch.Tensor,
    ) -> None:
        stream_id = int(
            torch._C._cuda_getCurrentRawStream(x_data.device.index)
        )
        key = (x_data.device.index, stream_id)
        cached = self.runners.get(key)
        if cached is None:
            with _CONFIG_LOCK:
                cached = self.runners.get(key)
                if cached is None:
                    x = _packed_weight_from_tensors(
                        x_data,
                        x_scales,
                        self.problem.m,
                        self.problem.k,
                        self.x_scale_layout,
                    )
                    weight = _packed_weight_from_tensors(
                        weight_data,
                        weight_scales,
                        self.problem.n,
                        self.problem.k,
                        self.weight_scale_layout,
                    )
                    _validate_packed_linear_operands(x, weight)
                    resolved_key = _resolve_packed_inference_request(
                        self.problem,
                        weight,
                        x=x,
                        config_key=self.config_key,
                    )
                    config = _packed_gemm_config(
                        self.problem,
                        self.x_scale_layout,
                        self.weight_scale_layout,
                        resolved_key,
                    )
                    cached = (
                        compile_mxfp8_gemm(
                            MXFP8Problem(
                                self.problem.m,
                                self.problem.n,
                                int(x_data.shape[-1]),
                            ),
                            config.gemm,
                        ),
                        config.l2_fetch_granularity,
                    )
                    self.runners[key] = cached
        launcher, l2_fetch_granularity = cached
        _ensure_l2_fetch_granularity(l2_fetch_granularity)
        launcher(
            x_data,
            weight_data,
            x_scales,
            weight_scales,
            out,
        )


class _InductorFullyPrequantRegistry(dict[tuple[object, ...], object]):
    def __missing__(self, key: tuple[object, ...]) -> object:
        config_key, m, n, k, x_scale_layout, weight_scale_layout = key
        launcher = _InductorFullyPrequantLauncher(
            str(config_key),
            int(m),
            int(n),
            int(k),
            str(x_scale_layout),
            str(weight_scale_layout),
        )
        with _CONFIG_LOCK:
            existing = self.get(key)
            if existing is not None:
                return existing
            self[key] = launcher
        return launcher


_INDUCTOR_FULLY_PREQUANT_LAUNCHERS = _InductorFullyPrequantRegistry()


def _register_packed_inductor_lowerings() -> None:
    from ._managed import install
    install()
    from torch._inductor import ir
    from torch._inductor.lowering import register_lowering

    torch._rtx_mxfp8_weight_prequant_launchers = (
        _INDUCTOR_WEIGHT_PREQUANT_LAUNCHERS
    )
    torch._rtx_mxfp8_fully_prequant_launchers = (
        _INDUCTOR_FULLY_PREQUANT_LAUNCHERS
    )

    @register_lowering(
        torch.ops.rtx.mxfp8_linear_dynamic_x_prequant_w.default,
        type_promotion_kind=None,
    )
    def lower_weight_prequant(
        x,
        weight_data,
        weight_scales,
        n,
        k,
        weight_scale_layout,
        config_key,
    ):
        inputs = [
            ir.ExternKernel.require_contiguous(
                ir.ExternKernel.realize_input(value)
            )
            for value in (x, weight_data, weight_scales)
        ]
        m = x.get_size()[0]
        launcher_key = (config_key, n, k, weight_scale_layout)
        return ir.TensorBox.create(
            ir.ExternKernelOut(
                layout=ir.FixedLayout(
                    device=x.get_device(),
                    dtype=torch.bfloat16,
                    size=[m, n],
                    stride=[n, 1],
                ),
                inputs=inputs,
                python_kernel_name=(
                    "torch._rtx_mxfp8_weight_prequant_launchers"
                    f"[{launcher_key!r}]"
                ),
            )
        )

    @register_lowering(
        torch.ops.rtx.mxfp8_linear_prequantized.default,
        type_promotion_kind=None,
    )
    def lower_fully_prequantized(
        x_data,
        weight_data,
        x_scales,
        weight_scales,
        m,
        n,
        k,
        x_scale_layout,
        weight_scale_layout,
        config_key,
    ):
        inputs = [
            ir.ExternKernel.require_contiguous(
                ir.ExternKernel.realize_input(value)
            )
            for value in (x_data, weight_data, x_scales, weight_scales)
        ]
        launcher_key = (
            config_key,
            m,
            n,
            k,
            x_scale_layout,
            weight_scale_layout,
        )
        return ir.TensorBox.create(
            ir.ExternKernelOut(
                layout=ir.FixedLayout(
                    device=x_data.get_device(),
                    dtype=torch.bfloat16,
                    size=[m, n],
                    stride=[n, 1],
                ),
                inputs=inputs,
                python_kernel_name=(
                    "torch._rtx_mxfp8_fully_prequant_launchers"
                    f"[{launcher_key!r}]"
                ),
            )
        )


_register_packed_inductor_lowerings()


def _run_weight_prequantized(
    x: torch.Tensor,
    weight: MXFP8Tensor,
    config_key: str,
) -> torch.Tensor:
    n, k = mxfp8_matrix_shape(weight)
    return _mxfp8_linear_dynamic_x_prequant_w_op(
        x,
        mxfp8_qdata_2d(weight),
        mxfp8_scales_for_kernel(weight),
        n,
        k,
        mxfp8_scale_layout(weight),
        config_key,
    )


def _run_fully_prequantized(
    x: MXFP8Tensor,
    weight: MXFP8Tensor,
    config_key: str,
) -> torch.Tensor:
    problem = _validate_packed_linear_operands(x, weight)
    return _mxfp8_linear_prequantized_op(
        mxfp8_qdata_2d(x),
        mxfp8_qdata_2d(weight),
        mxfp8_scales_for_kernel(x),
        mxfp8_scales_for_kernel(weight),
        problem.m,
        problem.n,
        problem.k,
        mxfp8_scale_layout(x),
        mxfp8_scale_layout(weight),
        config_key,
    )


def _default_packed_inference_config(
    problem: MXFP8Problem,
    weight: MXFP8Tensor,
    x: MXFP8Tensor | None,
) -> MXFP8PrequantConfig:
    weight_layout = mxfp8_scale_layout(weight)
    if x is None:
        if weight_layout == "row_major":
            layouts = ("row_major", "row_major")
        elif problem.m % 128 == 0:
            layouts = ("mma128", "mma128")
        elif problem.m % 64 == 0:
            layouts = ("mma64", "mma128")
        else:
            raise RuntimeError(
                "native packed W requires M divisible by 64 for a compatible "
                "activation scale layout"
            )
    else:
        layouts = (mxfp8_scale_layout(x), weight_layout)
    if layouts == ("row_major", "row_major"):
        return DEFAULT_MXFP8_INFERENCE_CONFIG
    if layouts == ("mma128", "mma128"):
        gemm = MXFP8GemmConfig(
            atom_layout_m=4,
            scale_role="tma",
            scale_layout="mma128",
            epilogue="direct",
            store_vec=1,
        )
    elif layouts == ("mma64", "mma128"):
        gemm = MXFP8GemmConfig(
            tile_m=64,
            atom_layout_m=2,
            stages=1,
            scale_role="tma",
            scale_layout="mma64x128",
            epilogue="direct",
            store_vec=1,
        )
    else:
        raise RuntimeError(
            f"no MXFP8 GEMM transport accepts packed layouts {layouts}"
        )
    return MXFP8PrequantConfig(
        quant=replace(MXFP8QuantConfig(), scale_layout=layouts[0]),
        weight_quant=replace(MXFP8QuantConfig(), scale_layout=layouts[1]),
        gemm=gemm,
        quant_launches="separate",
    )


def _resolve_packed_inference_config(
    problem: MXFP8Problem,
    weight: MXFP8Tensor,
    *,
    x: MXFP8Tensor | None,
    explicit: MXFP8PrequantConfig | None,
    autotune: AutotuneMode | bool | None,
    tuning_policy: object | None,
    cache_dir: Path | str | None,
) -> MXFP8PrequantConfig:
    if explicit is not None:
        return explicit
    fallback = _default_packed_inference_config(problem, weight, x)
    weight_layout = mxfp8_scale_layout(weight)
    x_layout = None if x is None else mxfp8_scale_layout(x)
    mode = _autotune_mode(autotune)
    if (
        mode == "off"
        or torch.compiler.is_compiling()
        or not torch.cuda.is_available()
    ):
        return fallback
    selection_key = (
        "fully_prequantized" if x is not None else "weight_prequantized",
        weight.device.index,
        problem.m,
        problem.n,
        problem.k,
        x_layout,
        weight_layout,
        mode,
        repr(tuning_policy),
        None if cache_dir is None else str(Path(cache_dir).expanduser()),
    )
    cached_selection = _PACKED_INFERENCE_SELECTIONS.get(selection_key)
    if cached_selection is not None:
        return cached_selection
    from .autotune.winners import (
        load_runtime_winner,
        runtime_winner_key,
        runtime_tuning_lock,
    )
    from .autotune.runtime import balanced_effort_policy
    from .inference_autotune import (
        _fully_prequant_variant,
        fully_prequant_config_from_dict,
        tune_mxfp8_inference_state,
        weight_prequant_config_from_dict,
    )

    if x is None:
        from .configs import MXFP8WeightPrequantConfig

        family = "mxfp8_weight_prequant_fwd"
        variant = f"w-{weight_layout}"
        key = runtime_winner_key(
            family, problem, device=weight.device, variant=variant
        )
        selected = load_runtime_winner(
            key,
            weight_prequant_config_from_dict,
            root=cache_dir,
            tuning_policy=tuning_policy if mode == 'balanced' else None,
            rejection=lambda config: (
                config.rejection(problem)
                or (
                    "cached weight scale layout does not match packed W"
                    if config.operand_scale_layouts[1] != weight_layout
                    else None
                )
            ),
        )
        if selected is None:
            if mode not in ("balanced", "coordinate"):
                _PACKED_INFERENCE_SELECTIONS[selection_key] = fallback
                return fallback
            with runtime_tuning_lock(key, root=cache_dir):
                selected = load_runtime_winner(
                    key,
                    weight_prequant_config_from_dict,
                    root=cache_dir,
                    tuning_policy=tuning_policy if mode == 'balanced' else None,
                    rejection=lambda config: (
                        config.rejection(problem)
                        or (
                            "cached weight scale layout does not match packed W"
                            if config.operand_scale_layouts[1] != weight_layout
                            else None
                        )
                    ),
                )
                if selected is None:
                    from .autotune.runtime import run_runtime_config_tuner
                    selected = run_runtime_config_tuner(tune_mxfp8_inference_state,
                        problem,
                        state="weight_prequantized",
                        weight_layout=weight_layout,
                        device=weight.device,
                        cache_dir=cache_dir,
                        policy=(
                            tuning_policy
                            if tuning_policy is not None or mode == "coordinate"
                            else balanced_effort_policy()
                        ),
                    )
        assert isinstance(selected, MXFP8WeightPrequantConfig)
        resolved = MXFP8PrequantConfig(
            quant=selected.quant_x,
            weight_quant=selected.weight_packing_quant(),
            gemm=selected.gemm,
            quant_launches="separate",
            l2_fetch_granularity=selected.l2_fetch_granularity,
        )
        _PACKED_INFERENCE_SELECTIONS[selection_key] = resolved
        return resolved

    from .configs import MXFP8FullyPrequantConfig

    family = "mxfp8_fully_prequant_fwd"
    assert x_layout is not None
    variant = _fully_prequant_variant(x_layout, weight_layout, tuning_policy)
    key = runtime_winner_key(
        family, problem, device=weight.device, variant=variant
    )
    selected = load_runtime_winner(
        key,
        fully_prequant_config_from_dict,
        root=cache_dir,
        tuning_policy=tuning_policy if mode == 'balanced' else None,
        rejection=lambda config: (
            config.rejection(problem)
            or (
                "cached operand layouts do not match packed X/W"
                if config.operand_scale_layouts
                != (x_layout, weight_layout)
                else None
            )
        ),
    )
    if selected is None:
        if mode not in ("balanced", "coordinate"):
            _PACKED_INFERENCE_SELECTIONS[selection_key] = fallback
            return fallback
        with runtime_tuning_lock(key, root=cache_dir):
            selected = load_runtime_winner(
                key,
                fully_prequant_config_from_dict,
                root=cache_dir,
                tuning_policy=tuning_policy if mode == 'balanced' else None,
                rejection=lambda config: (
                    config.rejection(problem)
                    or (
                        "cached operand layouts do not match packed X/W"
                        if config.operand_scale_layouts
                        != (x_layout, weight_layout)
                        else None
                    )
                ),
            )
            if selected is None:
                from .autotune.runtime import run_runtime_config_tuner
                selected = run_runtime_config_tuner(tune_mxfp8_inference_state,
                    problem,
                    state="fully_prequantized",
                    activation_layout=x_layout,
                    weight_layout=weight_layout,
                    device=weight.device,
                    cache_dir=cache_dir,
                    policy=(
                        tuning_policy
                        if tuning_policy is not None or mode == "coordinate"
                        else balanced_effort_policy()
                    ),
                )
    assert isinstance(selected, MXFP8FullyPrequantConfig)
    resolved = MXFP8PrequantConfig(
        quant=selected.activation_packing_quant(),
        weight_quant=selected.weight_packing_quant(),
        gemm=selected.gemm,
        quant_launches="separate",
        l2_fetch_granularity=selected.l2_fetch_granularity,
    )
    _PACKED_INFERENCE_SELECTIONS[selection_key] = resolved
    return resolved


def _resolve_packed_inference_request(
    problem: MXFP8Problem,
    weight: MXFP8Tensor,
    *,
    x: MXFP8Tensor | None,
    config_key: str,
) -> str:
    request = _PACKED_INFERENCE_AUTOTUNE_REQUESTS.get(config_key)
    if request is None:
        return config_key
    selected = _resolve_packed_inference_config(
        problem,
        weight,
        x=x,
        explicit=None,
        autotune=request.mode,
        tuning_policy=request.policy,
        cache_dir=request.cache_dir,
    )
    return _intern_prequant_config(selected)


def _packed_inference_config_key(
    problem: MXFP8Problem,
    weight: MXFP8Tensor,
    *,
    x: MXFP8Tensor | None,
    explicit: MXFP8PrequantConfig | None,
    autotune: AutotuneMode | bool | None,
    tuning_policy: object | None,
    cache_dir: Path | str | None,
) -> str:
    mode = _autotune_mode(autotune)
    if explicit is not None or mode == "off":
        selected = _resolve_packed_inference_config(
            problem,
            weight,
            x=x,
            explicit=explicit,
            autotune=mode,
            tuning_policy=tuning_policy,
            cache_dir=cache_dir,
        )
        return _intern_prequant_config(selected)
    # The request token remains opaque to Dynamo/Inductor. The custom-op
    # implementation resolves it against the real device, shape, and physical
    # operand layouts on first execution.
    return _intern_packed_inference_autotune_request(
        mode, tuning_policy, cache_dir
    )


def _launch_training_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
) -> torch.Tensor:
    """Launch either registered MXFP8 forward family for the autograd op."""

    if config_key in _CONFIGS or config_key in _FWD_AUTOTUNE_REQUESTS:
        return _launch_fused(x, weight, config_key)
    out = torch.empty(
        (x.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=x.device
    )
    _launch_prequant_out(x, weight, config_key, out)
    return out


def mxfp8_linear(
    x: torch.Tensor | MXFP8Tensor,
    weight: torch.Tensor | MXFP8Tensor,
    *,
    forward_config: MXFP8FwdConfig | None = None,
    config: MXFP8FwdConfig | None = None,
    autotune: AutotuneMode | bool | None = None,
    tuning_policy: object | None = None,
    autotune_cache_dir: Path | str | None = None,
    backend: MXFP8Backend = "auto",
    dynamic_config: MXFP8PrequantConfig | None = None,
    prequant_config: MXFP8PrequantConfig | None = None,
    backward_config: "MXFP8BwdConfig | None" = None,
) -> torch.Tensor:
    """Apply MXFP8 linear in dynamic or prequantized inference states.

    Leading activation dimensions are flattened for the kernel and restored in
    the BF16 result. A packed weight makes the operation inference-only; a
    packed activation additionally skips all quantization in this invocation.
    """

    if config is not None and forward_config is not None:
        raise ValueError("pass only forward_config, not both config aliases")
    if prequant_config is not None and dynamic_config is not None:
        raise ValueError(
            "pass only dynamic_config, not both materialized config aliases"
        )
    config = forward_config if forward_config is not None else config
    prequant_config = (
        dynamic_config if dynamic_config is not None else prequant_config
    )
    backend = _normalize_mxfp8_backend(backend)
    if isinstance(weight, MXFP8Tensor):
        validate_mxfp8_tensor(weight)
        weight_rows, weight_k = mxfp8_matrix_shape(weight)
        if isinstance(x, MXFP8Tensor):
            _x_rows, x_k = mxfp8_matrix_shape(x)
            if x_k != weight_k:
                raise ValueError("packed activation and weight K must match")
            problem = _validate_packed_linear_operands(x, weight)
            key = _packed_inference_config_key(
                problem,
                weight,
                x=x,
                explicit=prequant_config,
                autotune=autotune,
                tuning_policy=tuning_policy,
                cache_dir=autotune_cache_dir,
            )
            out = _run_fully_prequantized(x, weight, key)
            logical_shape = getattr(x, "_rtx_logical_shape", tuple(x.shape))
            return out.reshape(*logical_shape[:-1], weight_rows)
        if x.ndim < 1 or x.shape[-1] != weight_k:
            raise ValueError(
                f"expected activation [..., {weight_k}], got {x.shape}"
            )
        if x.device.type != "cuda" or weight.device.type != "cuda":
            raise ValueError("dynamic-X/prequant-W MXFP8 execution requires CUDA")
        if x.device != weight.device:
            raise ValueError("dynamic X and packed W must be on one CUDA device")
        if x.dtype is not torch.bfloat16:
            raise TypeError(f"dynamic MXFP8 activation must be BF16, got {x.dtype}")
        if torch.is_grad_enabled() and x.requires_grad:
            raise RuntimeError(
                "prequantized MXFP8 weights are inference-only and cannot "
                "participate in autograd"
            )
        leading_shape = x.shape[:-1]
        x_2d = x.reshape(-1, x.shape[-1])
        problem = MXFP8Problem(int(x_2d.shape[0]), weight_rows, weight_k)
        key = _packed_inference_config_key(
            problem,
            weight,
            x=None,
            explicit=prequant_config,
            autotune=autotune,
            tuning_policy=tuning_policy,
            cache_dir=autotune_cache_dir,
        )
        out = _run_weight_prequantized(x_2d, weight, key)
        return out.reshape(*leading_shape, weight_rows)
    if isinstance(x, MXFP8Tensor):
        raise TypeError("a prequantized MXFP8 activation requires a prequantized weight")

    if x.ndim < 1:
        raise ValueError("activation must have at least one dimension")
    if weight.ndim != 2:
        raise ValueError(f"weight must be [out_features, in_features], got {weight.shape}")
    if x.shape[-1] != weight.shape[1]:
        raise ValueError(
            f"in_features mismatch: activation K={x.shape[-1]}, weight K={weight.shape[1]}"
        )
    leading_shape = x.shape[:-1]
    x_2d = x.reshape(-1, x.shape[-1])
    _check_inputs(x_2d, weight)
    problem = MXFP8Problem(x_2d.shape[0], weight.shape[0], x_2d.shape[1])
    selected_prequant = prequant_config or _default_dynamic_prequant_config(problem)
    use_prequant = backend == "materialized" or (
        backend == "auto"
        and config is None
        and selected_prequant is not None
        and selected_prequant.rejection(problem) is None
    )
    if use_prequant:
        if selected_prequant is None:
            raise RuntimeError(f"materialized MXFP8 backend has no legal portable seed for {problem}")
        rejection = selected_prequant.rejection(problem)
        if rejection is not None:
            raise RuntimeError(
                f"materialized MXFP8 backend is unavailable: {rejection}"
            )
        mode = _autotune_mode(autotune)
        if prequant_config is not None or mode == "off":
            key = (
                _DEFAULT_MXFP8_PREQUANT_KEY
                if selected_prequant == DEFAULT_MXFP8_PREQUANT_CONFIG
                else _intern_prequant_config(selected_prequant)
            )
        else:
            # This request token survives torch.compile tracing. The generated
            # launcher resolves/tunes it against real tensors on first use.
            key = _intern_prequant_autotune_request(
                mode,
                tuning_policy,
                autotune_cache_dir,
                selected_prequant,
                select_preparation=backend == "auto" and config is None,
            )
        if torch.is_grad_enabled() and (
            x_2d.requires_grad or weight.requires_grad
        ):
            from .fp8_bwd import (
                _intern_bwd_config,
                _mxfp8_linear_train_op,
            )

            bwd_key = (
                _intern_bwd_config(backward_config)
                if backward_config is not None
                else _backward_config_key(
                    mode, tuning_policy, autotune_cache_dir
                )
            )
            out = _mxfp8_linear_train_op(x_2d, weight, key, bwd_key)
        else:
            out = _run_prequant(x_2d, weight, key)
        return out.reshape(*leading_shape, weight.shape[0])
    mode = _autotune_mode(autotune)
    if config is None and mode != "off" and torch.compiler.is_compiling():
        # Resolve the device/shape-specific runtime winner in the custom-op
        # implementation, outside Dynamo's graph-capture side effects.
        key = _intern_fwd_autotune_request(
            mode, tuning_policy, autotune_cache_dir
        )
    else:
        selected_config = _resolve_fwd_config(
            x_2d,
            weight,
            config=config,
            autotune=mode,
            tuning_policy=tuning_policy,
            cache_dir=autotune_cache_dir,
        )
        key = _intern_config(selected_config)
    if torch.is_grad_enabled() and (x_2d.requires_grad or weight.requires_grad):
        from .fp8_bwd import (
            _intern_bwd_config,
            _mxfp8_linear_train_op,
        )

        bwd_key = (
            _intern_bwd_config(backward_config)
            if backward_config is not None
            else _backward_config_key(mode, tuning_policy, autotune_cache_dir)
        )
        out = _mxfp8_linear_train_op(x_2d, weight, key, bwd_key)
    else:
        out = _mxfp8_linear_fwd_op(x_2d, weight, key)
    return out.reshape(*leading_shape, weight.shape[0])


def _autotune_mode(
    value: AutotuneMode | bool | None,
) -> CanonicalAutotuneMode:
    if isinstance(value, bool):
        return "coordinate" if value else "off"
    selected = (
        os.getenv("RTX_MXFP8_AUTOTUNE", os.getenv("RTX_AUTOTUNE", "balanced"))
        if value is None
        else value
    )
    if selected == "online":
        selected = "balanced"
    if selected not in ("off", "cache", "balanced", "coordinate"):
        raise ValueError(
            "autotune must be off, cache, balanced, online, or coordinate; "
            f"got {selected!r}"
        )
    return selected


def _backward_config_key(
    mode: AutotuneMode,
    policy: object | None,
    cache_dir: Path | str | None,
) -> str:
    from .fp8_bwd import (
        _DEFAULT_BWD_KEY,
        _intern_bwd_autotune_request,
    )

    return (
        _DEFAULT_BWD_KEY
        if mode == "off"
        else _intern_bwd_autotune_request(mode, policy, cache_dir)
    )


def _clear_runtime_caches(*, preserve_compiled=False) -> dict[str, object]:
    """Internal half of :func:`rtx.clear_runtime_caches`."""

    before = {
        "prequant": _PREQUANT_RUNNERS.stats(),
        "weight_prequant": _WEIGHT_PREQUANT_RUNNERS.stats(),
        "inductor_prequant_launchers": len(_INDUCTOR_PREQUANT_LAUNCHERS),
        "inductor_prequant_runners": sum(
            len(launcher.runners)
            for launcher in _INDUCTOR_PREQUANT_LAUNCHERS.values()
            if isinstance(launcher, _InductorPrequantLauncher)
        ),
        "inductor_fused_launchers": len(_INDUCTOR_FUSED_LAUNCHERS),
        "inductor_fused_runners": sum(
            len(launcher.runners)
            for launcher in _INDUCTOR_FUSED_LAUNCHERS.values()
            if isinstance(launcher, _InductorFusedLauncher)
        ),
        "inductor_weight_prequant_launchers": len(
            _INDUCTOR_WEIGHT_PREQUANT_LAUNCHERS
        ),
        "inductor_weight_prequant_runners": sum(
            len(launcher.runners)
            for launcher in _INDUCTOR_WEIGHT_PREQUANT_LAUNCHERS.values()
            if isinstance(launcher, _InductorWeightPrequantLauncher)
        ),
        "inductor_fully_prequant_launchers": len(
            _INDUCTOR_FULLY_PREQUANT_LAUNCHERS
        ),
        "inductor_fully_prequant_runners": sum(
            len(launcher.runners)
            for launcher in _INDUCTOR_FULLY_PREQUANT_LAUNCHERS.values()
            if isinstance(launcher, _InductorFullyPrequantLauncher)
        ),
    }
    # Retain the original aggregate names for callers that inspect release
    # telemetry while exposing per-family counts for the expanded frontend.
    before["inductor_launchers"] = (
        before["inductor_prequant_launchers"]
        + before["inductor_fused_launchers"]
        + before["inductor_weight_prequant_launchers"]
        + before["inductor_fully_prequant_launchers"]
    )
    before["inductor_runners"] = (
        before["inductor_prequant_runners"]
        + before["inductor_fused_runners"]
        + before["inductor_weight_prequant_runners"]
        + before["inductor_fully_prequant_runners"]
    )
    _PREQUANT_RUNNERS.clear()
    _WEIGHT_PREQUANT_RUNNERS.clear()
    for launcher in _INDUCTOR_PREQUANT_LAUNCHERS.values():
        if isinstance(launcher, _InductorPrequantLauncher):
            launcher.runners.clear()
    for launcher in _INDUCTOR_FUSED_LAUNCHERS.values():
        if isinstance(launcher, _InductorFusedLauncher):
            launcher.runners.clear()
    for launcher in _INDUCTOR_WEIGHT_PREQUANT_LAUNCHERS.values():
        if isinstance(launcher, _InductorWeightPrequantLauncher):
            launcher.runners.clear()
    for launcher in _INDUCTOR_FULLY_PREQUANT_LAUNCHERS.values():
        if isinstance(launcher, _InductorFullyPrequantLauncher):
            launcher.runners.clear()
    if not preserve_compiled:
        _PACKED_INFERENCE_SELECTIONS.clear()
        _PREQUANT_AUTOTUNE_SELECTIONS.clear()
        _FWD_AUTOTUNE_SELECTIONS.clear()
    return before


def _resolve_fwd_config(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    config: MXFP8FwdConfig | None,
    autotune: AutotuneMode | bool | None,
    tuning_policy: "CoordinateDescentPolicy | None",
    cache_dir: Path | str | None,
    defer_compiler_trace: bool = True,
) -> MXFP8FwdConfig:
    if config is not None:
        return config
    mode = _autotune_mode(autotune)
    if mode == "off":
        return DEFAULT_MXFP8_FWD_CONFIG
    # Tuning launches and synchronizes kernels; never start it from a compiler
    # trace. Cache-only selection is also skipped to keep graph capture pure.
    if defer_compiler_trace and torch.compiler.is_compiling():
        return DEFAULT_MXFP8_FWD_CONFIG

    from .autotune import (
        CoordinateDescentPolicy,
        load_cached_mxfp8_fwd_config,
        tune_mxfp8_fwd,
    )
    from .autotune.winners import (
        load_runtime_winner,
        runtime_winner_key,
        runtime_tuning_lock,
        save_runtime_winner,
    )

    problem = MXFP8Problem(x.shape[0], weight.shape[0], x.shape[1])
    winner_key = runtime_winner_key(
        "mxfp8_fused_fwd", problem, device=x.device,
        variant=_fwd_measurement_variant(tuning_policy),
    )
    cached = load_runtime_winner(
        winner_key,
        lambda value: fwd_config_from_dict(dict(value)),
        root=cache_dir,
        tuning_policy=tuning_policy if mode == 'balanced' else None,
        rejection=lambda candidate: candidate.implementation_rejection(problem),
    )
    if cached is None and _fwd_measurement_variant(tuning_policy) == 'default' and not (mode == 'balanced' and
                               getattr(tuning_policy, 'cache_behavior', 'reuse') == 'refine'):
        cached = load_cached_mxfp8_fwd_config(
            problem, device=x.device, cache_dir=cache_dir
        )
    if cached is not None or mode == "cache":
        return cached or DEFAULT_MXFP8_FWD_CONFIG

    with runtime_tuning_lock(winner_key, root=cache_dir):
        cached = load_runtime_winner(
            winner_key,
            lambda value: fwd_config_from_dict(dict(value)),
            root=cache_dir,
            tuning_policy=tuning_policy if mode == 'balanced' else None,
            rejection=lambda candidate: candidate.implementation_rejection(
                problem
            ),
        )
        if cached is not None:
            return cached
        policy = tuning_policy
        if policy is None and mode == "balanced":
            from .autotune.runtime import balanced_effort_policy

            policy = balanced_effort_policy()
        elif policy is None:
            policy = CoordinateDescentPolicy(
                time_budget_s=float(
                    os.getenv("RTX_MXFP8_AUTOTUNE_SECONDS", "1800")
                ),
                max_passes=int(os.getenv("RTX_MXFP8_AUTOTUNE_PASSES", "4")),
            )
        from .autotune.runtime import run_runtime_tuner
        result = run_runtime_tuner(tune_mxfp8_fwd,x,weight,policy=policy,cache_dir=cache_dir)
        serialized = fwd_config_to_dict(result.config)
        save_runtime_winner(
            winner_key,
            serialized,
            config_id=hashlib.sha256(
                json.dumps(serialized, sort_keys=True).encode()
            ).hexdigest()[:20],
            root=cache_dir,
            median_ms=result.median_ms,
            tuning_evidence=result.tuning_evidence,
            metadata={"source": "runtime_tuner"},
        )
        return result.config


class MXFP8Linear(nn.Module):
    """No-bias BF16-master linear with MXFP8 forward and backward GEMMs.

    ``forward_config`` and ``dynamic_config`` are the canonical low-level
    overrides. ``config`` and ``prequant_config`` remain compatibility aliases.
    Leave all four unset for runtime winner selection. See
    https://github.com/achiya-deri-work/rtx/blob/main/docs/mxfp8_linear.md.
    """

    __constants__ = ["in_features", "out_features", "backend", "weight_mode"]

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.bfloat16,
        forward_config: MXFP8FwdConfig | None = None,
        config: MXFP8FwdConfig | None = None,
        autotune: AutotuneMode | bool | None = None,
        tuning_policy: object | None = None,
        autotune_cache_dir: Path | str | None = None,
        backend: MXFP8Backend = "auto",
        dynamic_config: MXFP8PrequantConfig | None = None,
        prequant_config: MXFP8PrequantConfig | None = None,
        backward_config: "MXFP8BwdConfig | None" = None,
        packed_weight: MXFP8Tensor | None = None,
    ) -> None:
        super().__init__()
        if bias:
            raise NotImplementedError(
                "MXFP8Linear is a no-bias linear layer; pass bias=False"
            )
        if dtype is not torch.bfloat16:
            raise TypeError(f"MXFP8Linear parameters must be BF16, got {dtype}")
        if config is not None and forward_config is not None:
            raise ValueError("pass only forward_config, not both config aliases")
        if prequant_config is not None and dynamic_config is not None:
            raise ValueError(
                "pass only dynamic_config, not both materialized config aliases"
            )
        config = forward_config if forward_config is not None else config
        prequant_config = (
            dynamic_config if dynamic_config is not None else prequant_config
        )
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.forward_config = config
        self.dynamic_config = prequant_config
        # Compatibility attributes retained through the 1.x transition.
        self.config = config
        self.autotune = autotune
        self.tuning_policy = tuning_policy
        self.autotune_cache_dir = autotune_cache_dir
        self.backend = _normalize_mxfp8_backend(backend)
        self.prequant_config = prequant_config
        self.backward_config = backward_config
        self.weight_mode: WeightMode = (
            "prequantized" if packed_weight is not None else "dynamic"
        )
        selected_prequant = prequant_config or (
            DEFAULT_MXFP8_INFERENCE_CONFIG
            if packed_weight is not None
            else DEFAULT_MXFP8_PREQUANT_CONFIG
        )
        mode = _autotune_mode(autotune)
        if prequant_config is not None or mode == "off":
            self._prequant_config_key = _intern_prequant_config(
                selected_prequant
            )
        else:
            self._prequant_config_key = _intern_prequant_autotune_request(
                mode,
                tuning_policy,
                autotune_cache_dir,
                selected_prequant,
                select_preparation=self.backend == "auto" and self.config is None and packed_weight is None,
            )
        from .fp8_bwd import _intern_bwd_config

        self._backward_config_key = (
            _intern_bwd_config(backward_config)
            if backward_config is not None
            else _backward_config_key(
                mode, tuning_policy, autotune_cache_dir
            )
        )
        if packed_weight is None:
            self.weight = nn.Parameter(
                torch.empty(
                    (out_features, in_features), device=device, dtype=torch.bfloat16
                )
            )
            self.reset_parameters()
        else:
            validate_mxfp8_tensor(packed_weight)
            if mxfp8_matrix_shape(packed_weight) != (
                out_features,
                in_features,
            ):
                raise ValueError(
                    "packed MXFP8 weight shape must equal "
                    f"{(out_features, in_features)}, got "
                    f"{mxfp8_matrix_shape(packed_weight)}"
                )
            if mxfp8_orientation(packed_weight) != "row_major":
                raise ValueError("packed linear weights must be row-major")
            if device is not None:
                packed_weight = packed_weight.to(device)
            packed_layout = mxfp8_scale_layout(packed_weight)
            self.register_parameter("weight", None)
            self.register_buffer("weight_data", mxfp8_qdata_2d(packed_weight))
            self.register_buffer("weight_scales", packed_weight.scale)
            self.register_buffer(
                "weight_packing_meta",
                torch.tensor(
                    [
                        PACKED_OPERAND_SCHEMA_VERSION,
                        SCALE_LAYOUT_CODES[packed_layout],
                        self.in_features,
                        int(packed_weight.qdata.shape[-1]),
                    ],
                    dtype=torch.int64,
                    device=packed_weight.device,
                ),
            )
            self._weight_scale_layout = packed_layout
            self._weight_packing_schema = PACKED_OPERAND_SCHEMA_VERSION
            self.training = False

    @property
    def bias(self) -> None:
        return None

    def to(self, *args, **kwargs):
        if self.weight_mode == "prequantized":
            reject_packed_dtype_conversion(args, kwargs, format_name="MXFP8")
        return super().to(*args, **kwargs)

    def train(self, mode: bool = True):
        if self.weight_mode == "prequantized" and mode:
            raise RuntimeError(
                "a prequantized MXFP8Linear is inference-only; keep a dynamic "
                "BF16-master module for training"
            )
        return super().train(mode)

    def half(self):
        if self.weight_mode == "prequantized":
            raise TypeError("a prequantized MXFP8 module cannot be dtype-cast")
        return super().half()

    def float(self):
        if self.weight_mode == "prequantized":
            raise TypeError("a prequantized MXFP8 module cannot be dtype-cast")
        return super().float()

    def bfloat16(self):
        if self.weight_mode == "prequantized":
            raise TypeError("a prequantized MXFP8 module cannot be dtype-cast")
        return super().bfloat16()

    def type(self, dst_type=None):
        if self.weight_mode == "prequantized" and dst_type is not None:
            raise TypeError("a prequantized MXFP8 module cannot be dtype-cast")
        return super().type(dst_type)

    def reset_parameters(self) -> None:
        if self.weight is not None:
            nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    @property
    def packed_weight(self) -> MXFP8Tensor | None:
        if self.weight_mode != "prequantized":
            return None
        return make_mxfp8_tensor(
            self.weight_data,
            self.weight_scales,
            (self.out_features, self.in_features),
            self._weight_scale_layout,
        )

    @classmethod
    def from_float(
        cls,
        module: nn.Linear,
        *,
        prequant_config: MXFP8PrequantConfig | None = None,
    ) -> "MXFP8Linear":
        """Create an inference module with its weight quantized exactly once."""

        if module.bias is not None:
            raise NotImplementedError("MXFP8Linear.from_float requires bias=False")
        if module.weight.dtype is not torch.bfloat16:
            raise TypeError("MXFP8Linear.from_float requires a BF16 weight")
        selected = prequant_config or DEFAULT_MXFP8_INFERENCE_CONFIG
        packed = quantize_mxfp8(
            module.weight.detach(), config=selected.resolved_weight_quant()
        )
        return cls(
            module.in_features,
            module.out_features,
            bias=False,
            device=module.weight.device,
            prequant_config=prequant_config,
            packed_weight=packed,
        )

    def to_quantized_weight(
        self,
        *,
        prequant_config: MXFP8PrequantConfig | None = None,
    ) -> "MXFP8Linear":
        """Return an inference-only copy with a persistent packed weight."""

        if self.weight_mode == "prequantized":
            return self
        assert self.weight is not None
        selected = prequant_config or self.prequant_config or DEFAULT_MXFP8_INFERENCE_CONFIG
        packed = quantize_mxfp8(
            self.weight.detach(), config=selected.resolved_weight_quant()
        )
        return type(self)(
            self.in_features,
            self.out_features,
            bias=False,
            device=self.weight.device,
            config=self.config,
            autotune=self.autotune,
            tuning_policy=self.tuning_policy,
            autotune_cache_dir=self.autotune_cache_dir,
            backend=self.backend,
            prequant_config=(
                prequant_config
                if prequant_config is not None
                else self.prequant_config
            ),
            backward_config=self.backward_config,
            packed_weight=packed,
        )

    def forward(self, x: torch.Tensor | MXFP8Tensor) -> torch.Tensor:
        if hasattr(self, '_rtx_owned'):
            return self._rtx_owned(x)
        if self.weight_mode == "prequantized":
            packed_weight = self.packed_weight
            assert packed_weight is not None
            return mxfp8_linear(
                x,
                packed_weight,
                autotune=self.autotune,
                tuning_policy=self.tuning_policy,
                autotune_cache_dir=self.autotune_cache_dir,
                prequant_config=self.prequant_config,
            )
        if isinstance(x, MXFP8Tensor):
            raise TypeError(
                "a prequantized activation requires a prequantized module weight"
            )
        assert self.weight is not None
        use_prequant = self.backend == "materialized"
        if (
            self.backend == "auto"
            and self.config is None
            and x.ndim >= 1
            and x.shape[-1] == self.in_features
        ):
            candidate = self.prequant_config or DEFAULT_MXFP8_PREQUANT_CONFIG
            problem = MXFP8Problem(
                x.reshape(-1, self.in_features).shape[0],
                self.out_features,
                self.in_features,
            )
            use_prequant = candidate.rejection(problem) is None
        if use_prequant:
            if x.ndim < 1 or x.shape[-1] != self.in_features:
                raise ValueError(
                    f"expected activation [..., {self.in_features}], got {x.shape}"
                )
            leading_shape = x.shape[:-1]
            x_2d = x.reshape(-1, self.in_features)
            _check_inputs(x_2d, self.weight)
            problem = MXFP8Problem(x_2d.shape[0], self.out_features, self.in_features)
            if self.prequant_config is None and DEFAULT_MXFP8_PREQUANT_CONFIG.rejection(problem) is not None:
                # The constructor has no activation shape. Resolve an implicit
                # shape-compatible key in the shared functional path rather
                # than submitting its aligned-only constructor seed.
                return mxfp8_linear(
                    x, self.weight, config=self.config, autotune=self.autotune,
                    tuning_policy=self.tuning_policy, autotune_cache_dir=self.autotune_cache_dir,
                    backend=self.backend, prequant_config=self.prequant_config,
                    backward_config=self.backward_config,
                )
            if torch.is_grad_enabled() and (
                x_2d.requires_grad or self.weight.requires_grad
            ):
                from .fp8_bwd import _mxfp8_linear_train_op

                out = _mxfp8_linear_train_op(
                    x_2d,
                    self.weight,
                    self._prequant_config_key,
                    self._backward_config_key,
                )
            else:
                out = _run_prequant(
                    x_2d, self.weight, self._prequant_config_key
                )
            return out.reshape(*leading_shape, self.out_features)
        return mxfp8_linear(
            x,
            self.weight,
            config=self.config,
            autotune=self.autotune,
            tuning_policy=self.tuning_policy,
            autotune_cache_dir=self.autotune_cache_dir,
            backend=self.backend,
            prequant_config=self.prequant_config,
            backward_config=self.backward_config,
        )

    def explain(self, x: torch.Tensor | MXFP8Tensor) -> "LinearExecutionDecision":
        """Describe routing for ``x`` without compiling, benchmarking, or tuning."""

        from dataclasses import asdict

        from .selection import LinearExecutionDecision

        if isinstance(x, MXFP8Tensor):
            if self.weight_mode != "prequantized":
                raise TypeError(
                    "a prequantized activation requires a prequantized module weight"
                )
            m, k = mxfp8_matrix_shape(x)
            state = "fully_prequantized"
            family = "mxfp8_fully_prequant_fwd"
            backend = "materialized"
            config = self.prequant_config
        else:
            if x.ndim < 1 or x.shape[-1] != self.in_features:
                raise ValueError(
                    f"expected activation [..., {self.in_features}], got {x.shape}"
                )
            m, k = int(x.numel() // x.shape[-1]), int(x.shape[-1])
            if self.weight_mode == "prequantized":
                state = "weight_prequantized"
                family = "mxfp8_weight_prequant_fwd"
                backend = "materialized"
                config = self.prequant_config
            else:
                state = "dynamic"
                problem = MXFP8Problem(m, self.out_features, k)
                candidate = self.prequant_config or _default_dynamic_prequant_config(problem)
                materialized = self.backend == "materialized" or (
                    self.backend == "auto"
                    and self.config is None
                    and candidate is not None
                    and candidate.rejection(problem) is None
                )
                backend = "materialized" if materialized else "fused"
                family = (
                    "mxfp8_prequant_fwd"
                    if materialized
                    else "mxfp8_fused_fwd"
                )
                config = candidate if materialized else self.config
        mode = _autotune_mode(self.autotune)
        explicit = config is not None and (
            self.prequant_config is not None
            or (backend == "fused" and self.config is not None)
        )
        source = (
            "explicit"
            if explicit
            else "portable"
            if mode == "off"
            else "deferred_runtime"
        )
        return LinearExecutionDecision(
            format="mxfp8",
            operand_state=state,
            problem=(m, self.out_features, k),
            backend=backend,
            family=family,
            selection_source=source,
            autotune=mode,
            config={} if config is None else asdict(config),
            notes=(
                "Exact winner resolution is deferred to the registered runtime launcher."
                if source == "deferred_runtime"
                else "No compile or benchmark was performed."
            ,),
        )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias=False, format=E4M3xE8M0, backend={self.backend}, "
            f"weight_mode={self.weight_mode}"
        )


__all__ = [
    "DEFAULT_MXFP8_PREQUANT_CONFIG",
    "DEFAULT_MXFP8_INFERENCE_CONFIG",
    "MXFP8Linear",
    "MXFP8PrequantConfig",
    "mxfp8_linear",
    "quantize_mxfp8",
]
