"""Torch-facing MXFP8 linear backward composition and launcher cache."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING

import torch

from .kernels.mxfp8 import MXFP8Problem
from .kernels.mxfp8_bwd import (
    DEFAULT_FUSED_MXFP8_BWD_CONFIG,
    DEFAULT_MXFP8_BWD_CONFIG,
    MXFP8BwdConfig,
    MXFP8BwdMatmulConfig,
)
from .runtime import (BoundedCache, load_kernel_symbol, runner_cache_limit,
                      runner_cache_byte_limit, tensor_storage_bytes)
from ._workspace import persistent_scratch
from .types import AutotuneMode


def compile_mxfp8_gemm(*args, **kwargs):
    return load_kernel_symbol("mxfp8_gemm", "compile_mxfp8_gemm")(*args, **kwargs)


def compile_mxfp8_fwd(*args, **kwargs):
    return load_kernel_symbol("mxfp8_fwd", "compile_mxfp8_fwd")(*args, **kwargs)


def compile_mxfp8_split_fwd(*args, **kwargs):
    return load_kernel_symbol("mxfp8_fwd", "compile_mxfp8_split_fwd")(
        *args, **kwargs
    )


def compile_mxfp8_atomic_split_fwd(*args, **kwargs):
    return load_kernel_symbol("mxfp8_fwd", "compile_mxfp8_atomic_split_fwd")(
        *args, **kwargs
    )


def compile_mxfp8_cluster_split_fwd(*args, **kwargs):
    return load_kernel_symbol("mxfp8_fwd", "compile_mxfp8_cluster_split_fwd")(
        *args, **kwargs
    )


def compile_mxfp8_workspace_reduce(*args, **kwargs):
    return load_kernel_symbol("mxfp8_reduce", "compile_mxfp8_workspace_reduce")(
        *args, **kwargs
    )


def compile_mxfp8_quant(*args, **kwargs):
    return load_kernel_symbol("mxfp8_quant", "compile_mxfp8_quant")(*args, **kwargs)


def compile_mxfp8_transposed_quant(*args, **kwargs):
    return load_kernel_symbol("mxfp8_quant", "compile_mxfp8_transposed_quant")(
        *args, **kwargs
    )


def compile_mxfp8_oriented_dual_quant(*args, **kwargs):
    return load_kernel_symbol("mxfp8_quant", "compile_mxfp8_oriented_dual_quant")(
        *args, **kwargs
    )


def compile_mxfp8_backward_quad_quant(*args, **kwargs):
    return load_kernel_symbol(
        "mxfp8_quant", "compile_mxfp8_backward_quad_quant"
    )(*args, **kwargs)

if TYPE_CHECKING:
    from .autotune import CoordinateDescentPolicy

BWD_FRONTEND_REVISION = 7


def _zero_tensor_async(tensor: torch.Tensor) -> None:
    """Enqueue a raw-stream memset without creating an eager Torch op."""

    from cuda.bindings import runtime

    stream = int(torch._C._cuda_getCurrentRawStream(tensor.device.index))
    result = runtime.cudaMemsetAsync(
        int(tensor.data_ptr()), 0, int(tensor.nbytes), stream
    )
    status = result[0] if isinstance(result, tuple) else result
    if status != runtime.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudaMemsetAsync failed with {status}")


def _allocate_scales(
    rows: int,
    k: int,
    scale_layout: str,
    device: torch.device,
) -> torch.Tensor:
    return torch.empty(_scale_shape(rows,k,scale_layout),
                       dtype=torch.float8_e8m0fnu,device=device)


def _scale_shape(rows, k, scale_layout):
    if scale_layout == "row_major":
        return (rows, (k+31)//32)
    tile_rows = 64 if scale_layout == "mma64" else 128
    return (rows // tile_rows, k // 128, 512)


def _serial_operand_views(dx_problem, dw_problem, dx_config, dw_config, device):
    """Cold allocation only. Each role aliases across sequential GEMMs, never
    within a GEMM. Both runners own views of the same storage for graph pins.
    """
    def shapes(p,c):
        k = c._packed_reduction_k(p)
        return ((p.m,k),(p.n,k),
                _scale_shape(p.m,k,c.quant_a.scale_layout),
                _scale_shape(p.n,k,c.resolved_quant_b().scale_layout))
    left,right=[],[]
    for i,(a,b) in enumerate(zip(shapes(dx_problem,dx_config),shapes(dw_problem,dw_config))):
        dtype=torch.float8_e4m3fn if i<2 else torch.float8_e8m0fnu
        storage=torch.empty(max(math.prod(a),math.prod(b)),dtype=dtype,device=device)
        left.append(storage[:math.prod(a)].view(a))
        right.append(storage[:math.prod(b)].view(b))
    return tuple(left),tuple(right)


@dataclass(slots=True)
class _MatmulRunner:
    quant_launches: str
    quant_a: object | None
    quant_b: object | None
    gemm: object
    quantized_a: torch.Tensor
    quantized_b: torch.Tensor
    scales_a: torch.Tensor
    scales_b: torch.Tensor
    workspace: torch.Tensor | None = None
    reducer: object | None = None
    zero_workspace: bool = False

    def quantize(self, source_a: torch.Tensor, source_b: torch.Tensor) -> None:
        assert self.quant_a is not None
        if self.quant_launches == "dual":
            self.quant_a(
                source_a,
                source_b,
                self.quantized_a,
                self.quantized_b,
                self.scales_a,
                self.scales_b,
            )
        else:
            self.quant_a(source_a, self.quantized_a, self.scales_a)
            assert self.quant_b is not None
            self.quant_b(source_b, self.quantized_b, self.scales_b)

    def matmul(self, out: torch.Tensor) -> None:
        from .execution import workspace_guard
        with workspace_guard(self.workspace):
            self._matmul(out)

    def _matmul(self, out: torch.Tensor) -> None:
        target = out
        if self.workspace is not None:
            if self.zero_workspace:
                _zero_tensor_async(self.workspace)
            target = self.workspace
        self.gemm(
            self.quantized_a,
            self.quantized_b,
            self.scales_a,
            self.scales_b,
            target,
        )
        if self.reducer is not None:
            assert self.workspace is not None
            self.reducer(self.workspace, out)

    def __call__(
        self,
        source_a: torch.Tensor,
        source_b: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        self.quantize(source_a, source_b)
        self.matmul(out)


@dataclass(slots=True)
class _FusedMatmulRunner:
    """One-launch dynamic MXFP8 matmul with logical source orientations."""

    launcher: object

    def __call__(
        self,
        source_a: torch.Tensor,
        source_b: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        self.launcher(source_a, source_b, out)


@dataclass(slots=True)
class _SplitFusedMatmulRunner:
    """Fused quantize/MMA split partials followed by one FP32 reduction."""

    partial: object
    reducer: object
    workspace: torch.Tensor

    def __call__(
        self,
        source_a: torch.Tensor,
        source_b: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        from .execution import workspace_guard
        with workspace_guard(self.workspace):
            self.partial(source_a, source_b, self.workspace)
            self.reducer(self.workspace, out)


@dataclass(slots=True)
class _AtomicSplitFusedMatmulRunner:
    """Zero, atomically accumulate FP32 split partials, then cast once."""

    partial: object
    converter: object
    accumulator: torch.Tensor
    accumulator_flat: torch.Tensor

    def __call__(
        self,
        source_a: torch.Tensor,
        source_b: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        from .execution import workspace_guard
        with workspace_guard(self.accumulator):
            _zero_tensor_async(self.accumulator)
            self.partial(source_a, source_b, self.accumulator)
            self.converter(self.accumulator_flat, out)


@dataclass(slots=True)
class _BwdRunner:
    execution_order: str
    dx: _MatmulRunner | _FusedMatmulRunner | _SplitFusedMatmulRunner | _AtomicSplitFusedMatmulRunner
    dw: _MatmulRunner | _FusedMatmulRunner | _SplitFusedMatmulRunner | _AtomicSplitFusedMatmulRunner
    quad_quant: object | None = None
    stream_schedule: str = "single"
    dx_stream: torch.cuda.Stream | None = None
    dw_stream: torch.cuda.Stream | None = None

    def quantize_quad(
        self,
        grad_output: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor,
    ) -> None:
        assert self.quad_quant is not None
        assert isinstance(self.dx, _MatmulRunner)
        assert isinstance(self.dw, _MatmulRunner)
        self.quad_quant(
            grad_output,
            weight,
            grad_output,
            x,
            self.dx.quantized_a,
            self.dx.quantized_b,
            self.dw.quantized_a,
            self.dw.quantized_b,
            self.dx.scales_a,
            self.dx.scales_b,
            self.dw.scales_a,
            self.dw.scales_b,
        )

    def __call__(
        self,
        grad_output: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor,
        grad_x: torch.Tensor,
        grad_weight: torch.Tensor,
    ) -> None:
        if self.quad_quant is not None:
            assert isinstance(self.dx, _MatmulRunner)
            assert isinstance(self.dw, _MatmulRunner)
            self.quantize_quad(grad_output, x, weight)
            if self.stream_schedule == "dual_stream":
                assert self.dx_stream is not None and self.dw_stream is not None
                caller = torch.cuda.current_stream(grad_output.device)
                self.dx_stream.wait_stream(caller)
                self.dw_stream.wait_stream(caller)
                with torch.cuda.stream(self.dx_stream):
                    self.dx.matmul(grad_x)
                with torch.cuda.stream(self.dw_stream):
                    self.dw.matmul(grad_weight)
                caller.wait_stream(self.dx_stream)
                caller.wait_stream(self.dw_stream)
                return
            if self.execution_order == "dw_first":
                self.dw.matmul(grad_weight)
                self.dx.matmul(grad_x)
            else:
                self.dx.matmul(grad_x)
                self.dw.matmul(grad_weight)
            return
        if self.stream_schedule == "dual_stream":
            assert self.dx_stream is not None and self.dw_stream is not None
            caller = torch.cuda.current_stream(grad_output.device)
            self.dx_stream.wait_stream(caller)
            self.dw_stream.wait_stream(caller)
            with torch.cuda.stream(self.dx_stream):
                self.dx(grad_output, weight, grad_x)
            with torch.cuda.stream(self.dw_stream):
                self.dw(grad_output, x, grad_weight)
            caller.wait_stream(self.dx_stream)
            caller.wait_stream(self.dw_stream)
            return
        if self.execution_order == "interleaved":
            # Interleave the two decomposed matmuls at launch granularity:
            # produce every quantized operand while the BF16 sources are hot,
            # then consume both pairs.  This is intentionally a real schedule
            # rather than an alias for dx_first/dw_first.  Fused runners cannot
            # expose their internal quantization boundary and are rejected by
            # MXFP8BwdConfig.implementation_rejection.
            assert isinstance(self.dx, _MatmulRunner)
            assert isinstance(self.dw, _MatmulRunner)
            self.dx.quantize(grad_output, weight)
            self.dw.quantize(grad_output, x)
            self.dx.matmul(grad_x)
            self.dw.matmul(grad_weight)
            return
        if self.execution_order == "dx_first":
            self.dx(grad_output, weight, grad_x)
            self.dw(grad_output, x, grad_weight)
        else:
            self.dw(grad_output, x, grad_weight)
            self.dx(grad_output, weight, grad_x)


@persistent_scratch
def _build_matmul_runner(
    *,
    problem: MXFP8Problem,
    config: MXFP8BwdMatmulConfig,
    device: torch.device,
    compile_quantizer: bool = True,
    operands: tuple[torch.Tensor, ...] | None = None,
    workspace_lane: str = 'ordered',
) -> _MatmulRunner | _FusedMatmulRunner | _SplitFusedMatmulRunner | _AtomicSplitFusedMatmulRunner:
    from .execution import split_workspace
    from .kernels.mxfp8_bwd import BF16_DW_BACKEND
    if config.backend == BF16_DW_BACKEND:
        from ._cublas_dw import CublasBF16DW
        return _FusedMatmulRunner(CublasBF16DW(problem))
    if config.backend == "fused":
        if config.reduction == "split_fp32_workspace":
            workspace = split_workspace(
                config.split_reduction * problem.m * problem.n,
                device=device,
                lane=workspace_lane,
            )
            return _SplitFusedMatmulRunner(
                compile_mxfp8_split_fwd(
                    problem,
                    config.fused,
                    a_orientation=config.a_orientation,
                    b_orientation=config.b_orientation,
                    split_reduction=config.split_reduction,
                    reduction_tile=config.reduction_tile,
                ),
                compile_mxfp8_workspace_reduce(
                    problem.m,
                    problem.n,
                    config.split_reduction,
                    algorithm=config.workspace_epilogue,
                    threads=config.reduction_threads,
                    vector=config.reduction_vector,
                    persistent_waves=config.reduction_waves,
                ),
                workspace,
            )
        if config.reduction == "split_fp32_atomic":
            flat = split_workspace(problem.m * problem.n, device, lane=workspace_lane)
            accumulator = flat.view(problem.m, problem.n)
            if hasattr(flat,'_rtx_workspace_lock'):
                accumulator._rtx_workspace_lock=flat._rtx_workspace_lock
            return _AtomicSplitFusedMatmulRunner(
                compile_mxfp8_atomic_split_fwd(
                    problem,
                    config.fused,
                    a_orientation=config.a_orientation,
                    b_orientation=config.b_orientation,
                    split_reduction=config.split_reduction,
                    reduction_tile=config.reduction_tile,
                ),
                compile_mxfp8_workspace_reduce(
                    problem.m,
                    problem.n,
                    1,
                    algorithm="serial",
                    threads=config.reduction_threads,
                    vector=config.reduction_vector,
                    persistent_waves=config.reduction_waves,
                ),
                accumulator,
                # Cold-path metadata view: the hot launcher performs no
                # eager reshape between the atomic kernel and its converter.
                accumulator.reshape(-1),
            )
        if config.reduction == "cluster_fp32":
            return _FusedMatmulRunner(
                compile_mxfp8_cluster_split_fwd(
                    problem,
                    config.fused,
                    a_orientation=config.a_orientation,
                    b_orientation=config.b_orientation,
                    split_reduction=config.split_reduction,
                    reduction_tile=config.reduction_tile,
                )
            )
        return _FusedMatmulRunner(
            compile_mxfp8_fwd(
                problem,
                config.fused,
                a_orientation=config.a_orientation,
                b_orientation=config.b_orientation,
            )
        )
    packed_k = config._packed_reduction_k(problem)
    pad_native_k = config._pads_native_reduction(problem)
    a_shape = (problem.m, packed_k)
    b_shape = (problem.n, packed_k)
    quant_b_config = config.resolved_quant_b()
    if operands is None:
        quantized_a = torch.empty(a_shape, dtype=torch.float8_e4m3fn, device=device)
        quantized_b = torch.empty(b_shape, dtype=torch.float8_e4m3fn, device=device)
        scales_a = _allocate_scales(problem.m,packed_k,config.quant_a.scale_layout,device)
        scales_b = _allocate_scales(problem.n,packed_k,quant_b_config.scale_layout,device)
    else:
        quantized_a,quantized_b,scales_a,scales_b = operands
    if not compile_quantizer:
        quant_a_launcher = None
        quant_b_launcher = None
    elif config.quant_launches == "dual":
        quant_a_launcher = compile_mxfp8_oriented_dual_quant(
            problem.m,
            problem.n,
            problem.k,
            config.quant_a,
            b_config=quant_b_config,
            a_orientation=config.a_orientation,
            b_orientation=config.b_orientation,
        )
        quant_b_launcher = None
    else:
        compile_a = (
            compile_mxfp8_transposed_quant
            if config.a_orientation == "transpose"
            else compile_mxfp8_quant
        )
        compile_b = (
            compile_mxfp8_transposed_quant
            if config.b_orientation == "transpose"
            else compile_mxfp8_quant
        )
        kwargs = {"pad_native_k": True} if pad_native_k else {}
        quant_a_launcher = compile_a(problem.m, problem.k, config.quant_a, **kwargs)
        quant_b_launcher = compile_b(problem.n, problem.k, quant_b_config, **kwargs)
    workspace = None
    reducer = None
    zero_workspace = False
    packed_problem=MXFP8Problem(problem.m,problem.n,packed_k)
    if config.reduction == "split_fp32_workspace":
        workspace = split_workspace(
            config.split_reduction * problem.m * problem.n,
            device=device,
            lane=workspace_lane,
        )
        gemm = compile_mxfp8_gemm(
            packed_problem,
            config.gemm,
            split_reduction=config.split_reduction,
            reduction_tile=config.reduction_tile,
            split_partition=config.split_partition,
        )
        reducer = compile_mxfp8_workspace_reduce(
            problem.m,
            problem.n,
            config.split_reduction,
            algorithm=config.workspace_epilogue,
            threads=config.reduction_threads,
            vector=config.reduction_vector,
            persistent_waves=config.reduction_waves,
        )
    elif config.reduction == "split_fp32_atomic":
        workspace = split_workspace(
            problem.m * problem.n,
            device=device,
            lane=workspace_lane,
        )
        zero_workspace = True
        gemm = compile_mxfp8_gemm(
            packed_problem,
            config.gemm,
            split_reduction=config.split_reduction,
            reduction_tile=config.reduction_tile,
            atomic_output=True,
        )
        reducer = compile_mxfp8_workspace_reduce(
            problem.m,
            problem.n,
            1,
            algorithm="serial",
            threads=config.reduction_threads,
            vector=config.reduction_vector,
            persistent_waves=config.reduction_waves,
        )
    elif config.reduction == "cluster_fp32":
        gemm = compile_mxfp8_gemm(
            packed_problem,
            config.gemm,
            split_reduction=config.split_reduction,
            reduction_tile=config.reduction_tile,
            cluster_output=True,
        )
    else:
        gemm = compile_mxfp8_gemm(packed_problem, config.gemm)
    return _MatmulRunner(
        quant_launches=config.quant_launches,
        quant_a=quant_a_launcher,
        quant_b=quant_b_launcher,
        gemm=gemm,
        quantized_a=quantized_a,
        quantized_b=quantized_b,
        scales_a=scales_a,
        scales_b=scales_b,
        workspace=workspace,
        reducer=reducer,
        zero_workspace=zero_workspace,
    )


@persistent_scratch
def _build_bwd_runner(
    problem: MXFP8Problem,
    config: MXFP8BwdConfig,
    device: torch.device,
) -> _BwdRunner:
    reason = config.implementation_rejection(problem)
    if reason is not None:
        raise RuntimeError(f"MXFP8 backward cannot run this configuration: {reason}")
    use_quad = config.quant_schedule in ("quad", "shared_g_quad", "vector_quad")
    dx_operands = dw_operands = None
    if config.operand_storage in ('serial_reuse', 'serial_reuse_partials'):
        dx_operands,dw_operands = _serial_operand_views(
            MXFP8Problem(problem.m,problem.k,problem.n),
            MXFP8Problem(problem.n,problem.k,problem.m),config.dx,config.dw,device)
    dx = _build_matmul_runner(
        problem=MXFP8Problem(problem.m, problem.k, problem.n),
        config=config.dx,
        device=device,
        compile_quantizer=not use_quad,
        operands=dx_operands,
        workspace_lane='dx' if config.stream_schedule == 'dual_stream' else 'ordered',
    )
    dw = _build_matmul_runner(
        problem=MXFP8Problem(problem.n, problem.k, problem.m),
        config=config.dw,
        device=device,
        compile_quantizer=not use_quad,
        operands=dw_operands,
        workspace_lane='dw' if config.stream_schedule == 'dual_stream' else 'ordered',
    )
    quad_quant = None
    if config.quant_schedule == "vector_quad":
        build = load_kernel_symbol("mxfp8_vector_quad", "compile_vector_quad")
        quad_quant = build(problem.m, problem.n, problem.k)
    elif use_quad:
        assert isinstance(dx, _MatmulRunner) and isinstance(dw, _MatmulRunner)
        quad_quant = compile_mxfp8_backward_quad_quant(
            problem.m,
            problem.k,
            problem.n,
            problem.n,
            problem.k,
            problem.m,
        config.dx.quant_a,
        config.dx.resolved_quant_b(),
        shared_g=config.quant_schedule == "shared_g_quad",
    )
    dx_stream = dw_stream = None
    if config.stream_schedule == "dual_stream":
        dx_stream = torch.cuda.Stream(device=device)
        dw_stream = torch.cuda.Stream(device=device)
    return _BwdRunner(
        execution_order=config.execution_order,
        dx=dx,
        dw=dw,
        quad_quant=quad_quant,
        stream_schedule=config.stream_schedule,
        dx_stream=dx_stream,
        dw_stream=dw_stream,
    )


_CONFIGS: dict[str, MXFP8BwdConfig] = {}
_AUTOTUNE_REQUESTS: dict[str, "_BwdAutotuneRequest"] = {}
_AUTOTUNE_SELECTIONS: dict[tuple[object, ...], str] = {}
_RUNNERS: BoundedCache[tuple[object, ...], _BwdRunner] = BoundedCache(
    runner_cache_limit("backward", 8), max_bytes=runner_cache_byte_limit("backward"),
    sizeof=tensor_storage_bytes,
)
_MATMUL_RUNNERS: BoundedCache[
    tuple[object, ...],
    _MatmulRunner
    | _FusedMatmulRunner
    | _SplitFusedMatmulRunner
    | _AtomicSplitFusedMatmulRunner,
] = BoundedCache(runner_cache_limit("backward_matmul", 8),
                 max_bytes=runner_cache_byte_limit("backward_matmul"),
                 sizeof=tensor_storage_bytes)
_LOCK = RLock()


@dataclass(frozen=True, slots=True)
class _BwdAutotuneRequest:
    mode: AutotuneMode
    policy: object | None
    cache_dir: str | None


def _bwd_measurement_variant(policy):
    mode = getattr(policy, 'backward_measurement_mode', 'host')
    variant = 'default' if mode in ('host','auto') else f'measurement_{mode}_v1'
    if getattr(policy, 'allow_bf16_dw', True):
        return f'{variant}_bf16_dw_v1'
    return variant


def _allow_legacy_bwd(mode, policy):
    if getattr(policy, "backward_measurement_mode", "host") == "cuda_graph":
        return False
    return mode != "balanced" or (
        getattr(policy, "cache_behavior", "reuse") != "refine"
        and _bwd_measurement_variant(policy) == "default"
    )


_MEASUREMENT_REQUEST_PREFIX = 'bwd-measurement-v1:'


def _compiled_bwd_measurement_key(config_key):
    """Resolve auto at lowering; embed enough data for disk-cache reuse."""
    request = _AUTOTUNE_REQUESTS.get(config_key)
    if request is None or getattr(request.policy,'backward_measurement_mode','host') != 'auto':
        return config_key
    from torch._inductor import config as inductor_config
    policy = replace(request.policy, backward_measurement_mode=(
        'cuda_graph' if inductor_config.triton.cudagraphs else 'host'))
    return _MEASUREMENT_REQUEST_PREFIX + json.dumps(dict(mode=request.mode,
        policy=asdict(policy),cache_dir=request.cache_dir),sort_keys=True,separators=(',',':'))


def _bwd_request_from_key(config_key):
    request = _AUTOTUNE_REQUESTS.get(config_key)
    if request is None and config_key.startswith(_MEASUREMENT_REQUEST_PREFIX):
        from .autotune.effort import AutotunePolicy
        payload = json.loads(config_key[len(_MEASUREMENT_REQUEST_PREFIX):])
        values = payload['policy']
        values['predictor_heads'] = tuple(values['predictor_heads'])
        policy = AutotunePolicy(**values)
        if policy.backward_measurement_mode not in ('host','cuda_graph'):
            raise ValueError('compiled backward request must have a resolved measurement mode')
        request = _BwdAutotuneRequest(payload['mode'],policy,payload['cache_dir'])
        with _LOCK:
            _AUTOTUNE_REQUESTS[config_key] = request
    return request


@torch.compiler.assume_constant_result
def _intern_bwd_config(config: MXFP8BwdConfig) -> str:
    config = config.normalized()
    value = asdict(config)
    if value['operand_storage'] == 'separate':
        del value['operand_storage']
    for leg in ('dx','dw'):
        if value[leg]['split_partition']=='uniform':
            del value[leg]['split_partition']
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    key = f"bwd-v{BWD_FRONTEND_REVISION}:{payload}"
    with _LOCK:
        _CONFIGS[key] = config
    return key


@torch.compiler.assume_constant_result
def _intern_bwd_autotune_request(
    mode: AutotuneMode,
    policy: object | None,
    cache_dir: Path | str | None,
) -> str:
    payload = {
        "mode": mode,
        "policy": None if policy is None else asdict(policy),
        "cache_dir": (
            None if cache_dir is None else str(Path(cache_dir).expanduser())
        ),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    key = (
        f"bwd-autotune:v{BWD_FRONTEND_REVISION}:"
        + hashlib.sha256(encoded.encode()).hexdigest()[:24]
    )
    with _LOCK:
        _AUTOTUNE_REQUESTS[key] = _BwdAutotuneRequest(
            mode, policy, payload["cache_dir"]
        )
    return key


_DEFAULT_BWD_KEY = _intern_bwd_config(DEFAULT_MXFP8_BWD_CONFIG)


def _default_bwd_config(problem: MXFP8Problem) -> MXFP8BwdConfig:
    """Prefer the measured decomposed baseline, using fused tails as needed."""

    # Native-layout materialization has a physical 128x128 scale contract.
    # Ragged logical dimensions belong to the fused kernel, which predicates
    # BF16 loads and zero-fills only the register/SMEM tail. Select it directly
    # so a ragged backward never depends on a failed decomposed compilation.
    if problem.m % 128 or problem.n % 128 or problem.k % 128:
        return DEFAULT_FUSED_MXFP8_BWD_CONFIG
    if DEFAULT_MXFP8_BWD_CONFIG.implementation_rejection(problem) is None:
        return DEFAULT_MXFP8_BWD_CONFIG
    return DEFAULT_FUSED_MXFP8_BWD_CONFIG


def _check_bwd_inputs(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
) -> MXFP8Problem:
    if grad_output.device.type != "cuda" or x.device.type != "cuda" or weight.device.type != "cuda":
        raise ValueError("MXFP8 backward only accepts CUDA tensors")
    if not (grad_output.device == x.device == weight.device):
        raise ValueError("grad_output, x, and weight must be on one CUDA device")
    if not (
        grad_output.dtype is torch.bfloat16
        and x.dtype is torch.bfloat16
        and weight.dtype is torch.bfloat16
    ):
        raise TypeError("MXFP8 backward expects BF16 grad_output, x, and weight")
    if grad_output.ndim != 2 or x.ndim != 2 or weight.ndim != 2:
        raise ValueError("internal MXFP8 backward expects three 2D tensors")
    problem = MXFP8Problem(int(x.shape[0]), int(weight.shape[0]), int(x.shape[1]))
    if weight.shape[1] != problem.k or grad_output.shape != (problem.m, problem.n):
        raise ValueError(
            f"backward shape mismatch: {grad_output.shape=} {x.shape=} {weight.shape=}"
        )
    return problem


def _launch_bwd(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    problem, runner, grad_output_c, x_c, weight_c = _resolve_bwd_runner(
        grad_output, x, weight, config_key
    )
    grad_x = torch.empty_like(x_c)
    grad_weight = torch.empty_like(weight_c)
    runner(grad_output_c, x_c, weight_c, grad_x, grad_weight)
    grad_x._base_inputs = (grad_output_c, x_c, weight_c)
    grad_weight._base_inputs = (grad_output_c, x_c, weight_c, grad_x)
    return grad_x, grad_weight


def _launch_bwd_out(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
    grad_x: torch.Tensor,
    grad_weight: torch.Tensor,
) -> None:
    """Allocation-free full backward launch used by Inductor out variants."""

    problem, runner, grad_output_c, x_c, weight_c = _resolve_bwd_runner(
        grad_output, x, weight, config_key
    )
    if grad_x.shape != x_c.shape or grad_x.dtype != x_c.dtype:
        raise ValueError("MXFP8 dX output has the wrong shape or dtype")
    if grad_weight.shape != weight_c.shape or grad_weight.dtype != weight_c.dtype:
        raise ValueError("MXFP8 dW output has the wrong shape or dtype")
    if grad_x.device != x_c.device or grad_weight.device != x_c.device:
        raise ValueError("MXFP8 backward outputs must share the input device")
    runner(grad_output_c, x_c, weight_c, grad_x, grad_weight)


def _resolve_bwd_context(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
    *,
    phase: str = "backward",
) -> tuple[
    MXFP8Problem,
    str,
    MXFP8BwdConfig,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    problem = _check_bwd_inputs(grad_output, x, weight)
    request = _bwd_request_from_key(config_key)
    from .autotune.preparation import preparation_selection_enabled
    if (request is not None and request.mode == "balanced"
            and preparation_selection_enabled(request.policy)):
        selection_key = (config_key, x.device.index, problem.m, problem.n, problem.k, phase)
        selected_key = _AUTOTUNE_SELECTIONS.get(selection_key)
        if selected_key is None:
            from .autotune.preparation_runtime import select_backward_config

            selected = select_backward_config(grad_output, x, weight, request, phase)
            selected_key = _intern_bwd_config(selected)
            _AUTOTUNE_SELECTIONS[selection_key] = selected_key
        return _resolve_bwd_context(grad_output, x, weight, selected_key, phase=phase)
    if request is not None:
        selection_key = (
            config_key,
            x.device.index,
            problem.m,
            problem.n,
            problem.k,
        )
        selected_key = _AUTOTUNE_SELECTIONS.get(selection_key)
        if selected_key is None:
            from .autotune.winners import (
                load_runtime_winner,
                runtime_winner_key,
                runtime_tuning_lock,
                save_runtime_winner,
            )
            from .bwd_autotune import (
                bwd_config_to_dict,
                bwd_config_from_dict,
                load_cached_mxfp8_bwd_config,
                tune_mxfp8_backward,
            )

            winner_key = runtime_winner_key(
                "mxfp8_bwd", problem, device=x.device,
                variant=_bwd_measurement_variant(request.policy),
            )
            selected = load_runtime_winner(
                winner_key,
                bwd_config_from_dict,
                root=request.cache_dir,
                tuning_policy=request.policy if request.mode == 'balanced' else None, backward=True,
                rejection=lambda candidate: candidate.implementation_rejection(
                    problem
                ),
            )
            if selected is None and _allow_legacy_bwd(request.mode, request.policy):
                selected = load_cached_mxfp8_bwd_config(
                    problem, device=x.device, cache_dir=request.cache_dir
                )
                if (selected is not None and selected.dw.backend == "cublas_bf16"
                        and not getattr(request.policy, "allow_bf16_dw", True)):
                    selected = None
            if selected is None and request.mode in ("balanced", "coordinate"):
                with runtime_tuning_lock(winner_key, root=request.cache_dir):
                    selected = load_runtime_winner(
                        winner_key,
                        bwd_config_from_dict,
                        root=request.cache_dir,
                        tuning_policy=request.policy if request.mode == 'balanced' else None, backward=True,
                        rejection=lambda candidate: (
                            candidate.implementation_rejection(problem)
                        ),
                    )
                    if selected is None:
                        policy = request.policy
                        if policy is None and request.mode == "balanced":
                            from .autotune.runtime import (
                                balanced_effort_policy,
                            )

                            policy = balanced_effort_policy()
                        from .autotune.runtime import run_runtime_tuner
                        result = run_runtime_tuner(tune_mxfp8_backward,
                            grad_output,
                            x,
                            weight,
                            policy=policy,
                            cache_dir=request.cache_dir,
                            initial=_default_bwd_config(problem),
                        )
                        selected = result.config
                        serialized = bwd_config_to_dict(selected)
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
            selected_key = _intern_bwd_config(
                selected or _default_bwd_config(problem)
            )
            _AUTOTUNE_SELECTIONS[selection_key] = selected_key
        config_key = selected_key
    config = _CONFIGS.get(config_key)
    if config is None:
        raise RuntimeError("unknown MXFP8 backward configuration key")
    reason = config.implementation_rejection(problem)
    if reason is not None and config == DEFAULT_MXFP8_BWD_CONFIG:
        # The decomposed legacy winner materializes native-layout scales and
        # therefore still needs aligned reduction axes.  Fused backward owns
        # its tail in registers/SMEM and is the correctness fallback for every
        # logical shape; no eager pad or BF16 GMEM temporary is introduced.
        fused_reason = DEFAULT_FUSED_MXFP8_BWD_CONFIG.implementation_rejection(
            problem
        )
        if fused_reason is None:
            config = DEFAULT_FUSED_MXFP8_BWD_CONFIG
            config_key = _intern_bwd_config(config)
            reason = None
    if reason is not None:
        raise RuntimeError(f"MXFP8 backward configuration cannot run: {reason}")
    major, _minor = torch.cuda.get_device_capability(x.device)
    if major != 12:
        raise RuntimeError(
            "native RTX MXFP8 backward requires SM120/SM121; "
            f"got {torch.cuda.get_device_capability(x.device)}"
        )
    grad_output_c = grad_output if grad_output.is_contiguous() else grad_output.contiguous()
    x_c = x if x.is_contiguous() else x.contiguous()
    # The dW-only launch reads X and dY. A packed optimizer can supply
    # a zero-stride shape carrier here without allocating a BF16 copy.
    weight_c = weight if phase == "dw" or weight.is_contiguous() else weight.contiguous()
    return problem, config_key, config, grad_output_c, x_c, weight_c


def _resolve_bwd_runner(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
) -> tuple[
    MXFP8Problem,
    _BwdRunner,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    return _bwd_runner_from_context(_resolve_bwd_context(grad_output, x, weight, config_key))


def _bwd_runner_from_context(context):
    """One validated context, shared stream-keyed ownership for paired callers."""
    problem, config_key, config, grad_output_c, x_c, weight_c = context
    runner=_cached_bwd_runner(problem,config_key,config,x_c.device)
    return problem, runner, grad_output_c, x_c, weight_c


def _bwd_runner_for_shape(problem,config_key,device):
    """Internal prequantized producer: no BF16 gradient placeholder allocation.

    The caller validates source tensors/device and fully produces both packed
    gradient orientations before consuming this runner. Runtime tuning requests
    require real gradients and are deliberately unsupported at this boundary.
    """
    config=_CONFIGS.get(config_key)
    if config is None:
        raise RuntimeError('shape-only runner requires an explicit backward configuration')
    reason=config.implementation_rejection(problem)
    if reason is not None:
        raise RuntimeError(f'MXFP8 backward configuration cannot run: {reason}')
    return _cached_bwd_runner(problem,config_key,config,device)


def _cached_bwd_runner(problem,config_key,config,device):
    stream = torch.cuda.current_stream(device)
    runner_key = (
        device.index,
        int(stream.cuda_stream),
        problem.m,
        problem.n,
        problem.k,
        config_key,
    )
    runner = _RUNNERS.get(runner_key)
    if runner is None:
        with _LOCK:
            runner = _RUNNERS.get(runner_key)
            if runner is None:
                runner = _build_bwd_runner(problem, config, device)
                _RUNNERS[runner_key] = runner
    return runner


@persistent_scratch
def _build_partial_bwd_runner(
    problem: MXFP8Problem,
    config: MXFP8BwdConfig,
    device: torch.device,
    gradient: str,
) -> (
    _MatmulRunner
    | _FusedMatmulRunner
    | _SplitFusedMatmulRunner
    | _AtomicSplitFusedMatmulRunner
):
    """Build only the matmul needed by a partial autograd request."""

    if gradient == "dx":
        matmul_problem = MXFP8Problem(problem.m, problem.k, problem.n)
        matmul_config = config.dx
    elif gradient == "dw":
        matmul_problem = MXFP8Problem(problem.n, problem.k, problem.m)
        matmul_config = config.dw
    else:  # internal invariant, kept explicit for direct tests and extensions
        raise ValueError(f"unknown backward gradient {gradient!r}")
    # A full backward quad schedule intentionally materializes four operands.
    # A partial request instead compiles the selected matmul's own dual
    # quantizer so the unused gradient creates no buffers or kernel launches.
    return _build_matmul_runner(
        problem=matmul_problem,
        config=matmul_config,
        device=device,
        compile_quantizer=True,
    )


def _resolve_partial_bwd_runner(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
    gradient: str,
) -> tuple[
    _MatmulRunner
    | _FusedMatmulRunner
    | _SplitFusedMatmulRunner
    | _AtomicSplitFusedMatmulRunner,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    return _partial_bwd_runner_from_context(
        _resolve_bwd_context(grad_output, x, weight, config_key, phase=gradient), gradient)


def _partial_bwd_runner_from_context(context, gradient):
    """Private lookup for an already validated context; retains no new tensors."""
    problem, config_key, config, grad_output_c, x_c, weight_c = context
    if gradient not in ('dx', 'dw'):
        raise ValueError(f'unknown backward gradient {gradient!r}')
    if config.operand_storage == 'serial_reuse_partials':
        # Explicit opt-in: unlike serial_reuse, construct/retain both legs.
        # Stream identity, byte limits and graph pins belong to _RUNNERS.
        _, runner, grad_output_c, x_c, weight_c = _bwd_runner_from_context(context)
        return getattr(runner, gradient), grad_output_c, x_c, weight_c
    stream = torch.cuda.current_stream(x_c.device)
    runner_key = (
        gradient,
        x_c.device.index,
        int(stream.cuda_stream),
        problem.m,
        problem.n,
        problem.k,
        config_key,
    )
    runner = _MATMUL_RUNNERS.get(runner_key)
    if runner is None:
        with _LOCK:
            runner = _MATMUL_RUNNERS.get(runner_key)
            if runner is None:
                runner = _build_partial_bwd_runner(
                    problem, config, x_c.device, gradient
                )
                _MATMUL_RUNNERS[runner_key] = runner
    return runner, grad_output_c, x_c, weight_c


def _launch_dx(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
) -> torch.Tensor:
    runner, grad_output_c, x_c, weight_c = _resolve_partial_bwd_runner(
        grad_output, x, weight, config_key, "dx"
    )
    grad_x = torch.empty_like(x_c)
    runner(grad_output_c, weight_c, grad_x)
    grad_x._base_inputs = (grad_output_c, x_c, weight_c)
    return grad_x


def _launch_dx_out(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
    grad_x: torch.Tensor,
) -> None:
    runner, grad_output_c, x_c, weight_c = _resolve_partial_bwd_runner(
        grad_output, x, weight, config_key, "dx"
    )
    if grad_x.shape != x_c.shape or grad_x.dtype != x_c.dtype:
        raise ValueError("MXFP8 dX output has the wrong shape or dtype")
    runner(grad_output_c, weight_c, grad_x)


def _launch_dw(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
) -> torch.Tensor:
    runner, grad_output_c, x_c, weight_c = _resolve_partial_bwd_runner(
        grad_output, x, weight, config_key, "dw"
    )
    grad_weight = torch.empty_like(weight_c)
    runner(grad_output_c, x_c, grad_weight)
    grad_weight._base_inputs = (grad_output_c, x_c, weight_c)
    return grad_weight


def _launch_dw_out(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
    grad_weight: torch.Tensor,
) -> None:
    runner, grad_output_c, x_c, weight_c = _resolve_partial_bwd_runner(
        grad_output, x, weight, config_key, "dw"
    )
    if grad_weight.shape != weight_c.shape or grad_weight.dtype != weight_c.dtype:
        raise ValueError("MXFP8 dW output has the wrong shape or dtype")
    runner(grad_output_c, x_c, grad_weight)


def _clear_runtime_caches(*, preserve_compiled=False) -> dict[str, object]:
    before = {
        "backward": _RUNNERS.stats(),
        "backward_matmul": _MATMUL_RUNNERS.stats(),
    }
    _RUNNERS.clear()
    _MATMUL_RUNNERS.clear()
    if not preserve_compiled:
        _AUTOTUNE_SELECTIONS.clear()
    return before


@torch.library.custom_op(
    "rtx::mxfp8_linear_bwd",
    mutates_args=(),
    device_types="cuda",
)
def _mxfp8_linear_bwd_op(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _launch_bwd(grad_output, x, weight, config_key)


@_mxfp8_linear_bwd_op.register_fake
def _mxfp8_linear_bwd_fake(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty_like(weight)


@torch.library.custom_op(
    "rtx::mxfp8_linear_bwd_packed",
    mutates_args=(),
    device_types="cuda",
)
def _mxfp8_linear_bwd_packed_op(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
) -> torch.Tensor:
    """Run the shared backward schedule into one non-aliasable allocation.

    A single storage object is intentional.  Inductor used to recycle one of
    the buffers produced by the generic two-output custom-op lowering when a
    compiled decoder contained several identical linears.  Packing dX and dW
    makes their joint lifetime explicit while preserving the backend's shared
    grad-output/X quantization and dual-stream GEMM schedule.
    """

    x_elements = x.numel()
    weight_offset = ((x_elements + 7) // 8) * 8
    packed = torch.empty(
        weight_offset + weight.numel(),
        dtype=x.dtype,
        device=x.device,
    )
    grad_x = packed[:x_elements].view_as(x)
    grad_weight = packed[weight_offset:].view_as(weight)
    _launch_bwd_out(
        grad_output,
        x,
        weight,
        config_key,
        grad_x,
        grad_weight,
    )
    packed._base_inputs = (grad_output, x, weight)
    return packed


@_mxfp8_linear_bwd_packed_op.register_fake
def _mxfp8_linear_bwd_packed_fake(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
) -> torch.Tensor:
    x_elements = x.numel()
    weight_offset = ((x_elements + 7) // 8) * 8
    return torch.empty(
        weight_offset + weight.numel(),
        dtype=x.dtype,
        device=x.device,
    )


@torch.library.custom_op(
    "rtx::mxfp8_linear_dx",
    mutates_args=(),
    device_types="cuda",
)
def _mxfp8_linear_dx_op(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
) -> torch.Tensor:
    return _launch_dx(grad_output, x, weight, config_key)


@_mxfp8_linear_dx_op.register_fake
def _mxfp8_linear_dx_fake(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
) -> torch.Tensor:
    return torch.empty_like(x)


@torch.library.custom_op(
    "rtx::mxfp8_linear_dw",
    mutates_args=(),
    device_types="cuda",
)
def _mxfp8_linear_dw_op(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
) -> torch.Tensor:
    return _launch_dw(grad_output, x, weight, config_key)


@_mxfp8_linear_dw_op.register_fake
def _mxfp8_linear_dw_fake(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
) -> torch.Tensor:
    return torch.empty_like(weight)


# Give Inductor allocation-free variants for every backward arity.  The
# functional custom ops remain the eager API, while compiled graphs allocate
# their result buffers in the memory planner and call these launch-only ops.
_BWD_OUT_LIBRARY = torch.library.Library("rtx", "FRAGMENT")
_BWD_OUT_TAGS = (
    (torch.Tag.out,) if hasattr(torch.Tag, "out") else ()
)
_BWD_OUT_LIBRARY.define(
    "mxfp8_linear_bwd.out("
    "Tensor grad_output, Tensor x, Tensor weight, str config_key, *, "
    "Tensor(a!) grad_x, Tensor(b!) grad_weight) -> (Tensor(a!), Tensor(b!))",
    tags=_BWD_OUT_TAGS,
)
_BWD_OUT_LIBRARY.define(
    "mxfp8_linear_dx.out("
    "Tensor grad_output, Tensor x, Tensor weight, str config_key, *, "
    "Tensor(a!) grad_x) -> Tensor(a!)",
    tags=_BWD_OUT_TAGS,
)
_BWD_OUT_LIBRARY.define(
    "mxfp8_linear_dw.out("
    "Tensor grad_output, Tensor x, Tensor weight, str config_key, *, "
    "Tensor(a!) grad_weight) -> Tensor(a!)",
    tags=_BWD_OUT_TAGS,
)


@torch.library.impl("rtx::mxfp8_linear_bwd.out", "cuda")
def _mxfp8_linear_bwd_out_op(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
    *,
    grad_x: torch.Tensor,
    grad_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    _launch_bwd_out(
        grad_output, x, weight, config_key, grad_x, grad_weight
    )
    return grad_x, grad_weight


@torch.library.register_fake("rtx::mxfp8_linear_bwd.out")
def _mxfp8_linear_bwd_out_fake(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
    *,
    grad_x: torch.Tensor,
    grad_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return grad_x, grad_weight


@torch.library.impl("rtx::mxfp8_linear_dx.out", "cuda")
def _mxfp8_linear_dx_out_op(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
    *,
    grad_x: torch.Tensor,
) -> torch.Tensor:
    _launch_dx_out(grad_output, x, weight, config_key, grad_x)
    return grad_x


@torch.library.register_fake("rtx::mxfp8_linear_dx.out")
def _mxfp8_linear_dx_out_fake(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
    *,
    grad_x: torch.Tensor,
) -> torch.Tensor:
    return grad_x


@torch.library.impl("rtx::mxfp8_linear_dw.out", "cuda")
def _mxfp8_linear_dw_out_op(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
    *,
    grad_weight: torch.Tensor,
) -> torch.Tensor:
    _launch_dw_out(grad_output, x, weight, config_key, grad_weight)
    return grad_weight


@torch.library.register_fake("rtx::mxfp8_linear_dw.out")
def _mxfp8_linear_dw_out_fake(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
    *,
    grad_weight: torch.Tensor,
) -> torch.Tensor:
    return grad_weight


def _mxfp8_bwd_compiler_visible(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Represent a full backward as two views of one functional result."""

    packed = _mxfp8_linear_bwd_packed_op(
        grad_output, x, weight, config_key
    )
    x_elements = x.numel()
    weight_offset = ((x_elements + 7) // 8) * 8
    return (
        packed[:x_elements].view_as(x),
        packed[weight_offset:].view_as(weight),
    )


def _mxfp8_dx_compiler_visible(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
) -> torch.Tensor:
    # Keep the functional op in the AOT graph. Its direct Inductor lowering
    # realizes contiguous inputs and owns one unaliased ExternKernelOut.
    return _mxfp8_linear_dx_op(grad_output, x, weight, config_key)


def _mxfp8_dw_compiler_visible(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    config_key: str,
) -> torch.Tensor:
    return _mxfp8_linear_dw_op(grad_output, x, weight, config_key)


class _InductorMXFP8BwdLauncher:
    """Direct generated-wrapper entry point for the shared dX+dW schedule."""

    def __init__(self, config_key: str) -> None:
        self.config_key = config_key

    def __call__(
        self,
        grad_output: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor,
        config_key: str,
        *,
        grad_x: torch.Tensor,
        grad_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _launch_bwd_out(
            grad_output,
            x,
            weight,
            self.config_key,
            grad_x,
            grad_weight,
        )
        return grad_x, grad_weight


class _InductorMXFP8BwdPackedLauncher:
    """Generated-wrapper entry point for a packed shared backward result."""

    def __init__(self, config_key: str) -> None:
        self.config_key = config_key

    def __call__(
        self,
        grad_output: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor,
        config_key: str,
        *,
        out: torch.Tensor,
    ) -> None:
        x_elements = x.numel()
        weight_offset = ((x_elements + 7) // 8) * 8
        grad_x = out[:x_elements].view_as(x)
        grad_weight = out[weight_offset:].view_as(weight)
        _launch_bwd_out(
            grad_output,
            x,
            weight,
            self.config_key,
            grad_x,
            grad_weight,
        )


class _InductorMXFP8PartialLauncher:
    def __init__(self, config_key: str, gradient: str) -> None:
        self.config_key = config_key
        self.gradient = gradient

    def __call__(
        self,
        grad_output: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor,
        config_key: str,
        *,
        out: torch.Tensor,
    ) -> None:
        if self.gradient == "dx":
            _launch_dx_out(grad_output, x, weight, self.config_key, out)
        else:
            _launch_dw_out(grad_output, x, weight, self.config_key, out)


class _InductorMXFP8BwdRegistry(dict[object, object]):
    def __missing__(self, key: object) -> object:
        if isinstance(key, tuple):
            config_key, gradient = key
            if gradient == "packed":
                launcher = _InductorMXFP8BwdPackedLauncher(config_key)
            else:
                launcher = _InductorMXFP8PartialLauncher(config_key, gradient)
        else:
            launcher = _InductorMXFP8BwdLauncher(str(key))
        with _LOCK:
            existing = self.get(key)
            if existing is not None:
                return existing
            self[key] = launcher
        return launcher


_INDUCTOR_BWD_LAUNCHERS = _InductorMXFP8BwdRegistry()


def _register_bwd_inductor_lowerings() -> None:
    from ._managed import install
    install()
    from torch._inductor import ir
    from torch._inductor.lowering import register_lowering

    torch._rtx_mxfp8_bwd_launchers = _INDUCTOR_BWD_LAUNCHERS

    @register_lowering(
        torch.ops.rtx.mxfp8_linear_bwd.default,
        type_promotion_kind=None,
    )
    def lower_bwd(grad_output, x, weight, config_key):
        # Two independent output nodes make dataflow/lifetimes explicit to
        # Inductor. Generic multi-output fallback allocation can alias dW
        # across repeated calls in a large AOTAutograd graph.
        return (
            lower_partial("dx", grad_output, x, weight, config_key),
            lower_partial("dw", grad_output, x, weight, config_key),
        )

    @register_lowering(
        torch.ops.rtx.mxfp8_linear_bwd_packed.default,
        type_promotion_kind=None,
    )
    def lower_bwd_packed(grad_output, x, weight, config_key):
        config_key = _compiled_bwd_measurement_key(config_key)
        inputs = [
            ir.ExternKernel.require_contiguous(
                ir.ExternKernel.realize_input(value)
            )
            for value in (grad_output, x, weight)
        ]
        x_size = x.get_size()
        weight_size = weight.get_size()
        x_elements = x_size[0] * x_size[1]
        weight_offset = ((x_elements + 7) // 8) * 8
        elements = weight_offset + weight_size[0] * weight_size[1]
        return ir.TensorBox.create(
            ir.ExternKernelOut(
                layout=ir.FixedLayout(
                    device=x.get_device(),
                    dtype=torch.bfloat16,
                    size=[elements],
                    stride=[1],
                ),
                inputs=inputs,
                constant_args=[config_key],
                python_kernel_name=(
                    "torch._rtx_mxfp8_bwd_launchers"
                    f"[{(config_key, 'packed')!r}]"
                ),
            )
        )

    def lower_partial(gradient, grad_output, x, weight, config_key):
        inputs = [
            ir.ExternKernel.require_contiguous(ir.ExternKernel.realize_input(value))
            for value in (grad_output, x, weight)
        ]
        layout_source = x if gradient == "dx" else weight
        size = layout_source.get_size()
        return ir.TensorBox.create(
            ir.ExternKernelOut(
                layout=ir.FixedLayout(
                    device=layout_source.get_device(),
                    dtype=torch.bfloat16,
                    size=size,
                    stride=[size[1], 1],
                ),
                inputs=inputs,
                constant_args=[config_key],
                python_kernel_name=(
                    "torch._rtx_mxfp8_bwd_launchers"
                    f"[{(config_key, gradient)!r}]"
                ),
            )
        )

    @register_lowering(
        torch.ops.rtx.mxfp8_linear_dx.default,
        type_promotion_kind=None,
    )
    def lower_dx(grad_output, x, weight, config_key):
        return lower_partial("dx", grad_output, x, weight, config_key)

    @register_lowering(
        torch.ops.rtx.mxfp8_linear_dw.default,
        type_promotion_kind=None,
    )
    def lower_dw(grad_output, x, weight, config_key):
        return lower_partial("dw", grad_output, x, weight, config_key)


_register_bwd_inductor_lowerings()


@torch.library.custom_op(
    "rtx::mxfp8_linear_train",
    mutates_args=(),
    device_types="cuda",
)
def _mxfp8_linear_train_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    forward_config_key: str,
    backward_config_key: str,
) -> torch.Tensor:
    from .fp8 import _launch_training_forward

    return _launch_training_forward(x, weight, forward_config_key)


@_mxfp8_linear_train_op.register_fake
def _mxfp8_linear_train_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    forward_config_key: str,
    backward_config_key: str,
) -> torch.Tensor:
    return torch.empty(
        (x.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=x.device
    )


def _register_train_fwd_inductor_lowering() -> None:
    from torch._inductor import ir
    from torch._inductor.lowering import register_lowering

    @register_lowering(
        torch.ops.rtx.mxfp8_linear_train.default,
        type_promotion_kind=None,
    )
    def lower_train_fwd(
        x,
        weight,
        forward_config_key,
        backward_config_key,
    ):
        # AOTAutograd has already captured backward_config_key in its backward
        # graph. The forward executable only needs the two tensor operands and
        # a family-specific, config-bound launch-only callable.
        from . import fp8 as fp8_frontend

        if (
            forward_config_key in fp8_frontend._CONFIGS
            or forward_config_key in fp8_frontend._FWD_AUTOTUNE_REQUESTS
        ):
            registry_name = "torch._rtx_mxfp8_fused_launchers"
        elif (
            forward_config_key in fp8_frontend._PREQUANT_CONFIGS
            or forward_config_key
            in fp8_frontend._PREQUANT_AUTOTUNE_REQUESTS
        ):
            registry_name = "torch._rtx_mxfp8_prequant_launchers"
        else:
            raise RuntimeError(
                "unknown MXFP8 training-forward configuration family"
            )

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
                    f"{registry_name}[{forward_config_key!r}]"
                ),
            )
        )


_register_train_fwd_inductor_lowering()


def _setup_train_context(ctx, inputs, output) -> None:
    x, weight, _forward_config_key, backward_config_key = inputs
    ctx.save_for_backward(x, weight)
    ctx.backward_config_key = backward_config_key


def _train_backward(ctx, grad_output: torch.Tensor):
    x, weight = ctx.saved_tensors
    need_x, need_weight = ctx.needs_input_grad[:2]
    grad_x = grad_weight = None
    if need_x and need_weight:
        grad_x, grad_weight = _mxfp8_bwd_compiler_visible(
            grad_output, x, weight, ctx.backward_config_key
        )
    elif need_x:
        grad_x = _mxfp8_dx_compiler_visible(
            grad_output, x, weight, ctx.backward_config_key
        )
    elif need_weight:
        grad_weight = _mxfp8_dw_compiler_visible(
            grad_output, x, weight, ctx.backward_config_key
        )
    return grad_x, grad_weight, None, None


torch.library.register_autograd(
    "rtx::mxfp8_linear_train",
    _train_backward,
    setup_context=_setup_train_context,
)


def mxfp8_linear_backward(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    config: MXFP8BwdConfig | None = None,
    autotune: AutotuneMode | bool | None = None,
    tuning_policy: "CoordinateDescentPolicy | None" = None,
    autotune_cache_dir: Path | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute BF16 dX and dW using independently quantized MXFP8 GEMMs.

    Leading dimensions of ``x`` and ``grad_output`` are flattened into the
    token/reduction dimension. The fused fallback handles ragged dimensions.
    Eligible decomposed split dW schedules can zero-fill the last native TMA
    scale tile while packing the logical reduction, without a BF16 copy.
    """

    if x.ndim < 1 or grad_output.ndim < 1 or weight.ndim != 2:
        raise ValueError("expected x/grad_output with leading dims and a 2D weight")
    if x.shape[:-1] != grad_output.shape[:-1]:
        raise ValueError("x and grad_output leading dimensions must match")
    if x.shape[-1] != weight.shape[1] or grad_output.shape[-1] != weight.shape[0]:
        raise ValueError("x, grad_output, and weight feature dimensions do not match")
    leading = x.shape[:-1]
    x_2d = x.reshape(-1, x.shape[-1])
    grad_2d = grad_output.reshape(-1, grad_output.shape[-1])
    selected = config
    if selected is None:
        mode: AutotuneMode
        if isinstance(autotune, bool):
            mode = "coordinate" if autotune else "off"
        else:
            mode = (
                os.getenv(
                    "RTX_MXFP8_BWD_AUTOTUNE",
                    os.getenv("RTX_AUTOTUNE", "balanced"),
                )
                if autotune is None
                else autotune
            )
        if mode == "online":
            mode = "balanced"
        if mode not in ("off", "cache", "balanced", "coordinate"):
            raise ValueError(
                "backward autotune must be off, cache, balanced, online, "
                "or coordinate; "
                f"got {mode!r}"
            )
        from .autotune.preparation import preparation_selection_enabled
        if mode == "balanced" and preparation_selection_enabled(tuning_policy):
            key = _intern_bwd_autotune_request(mode, tuning_policy, autotune_cache_dir)
            if torch.compiler.is_compiling():
                grad_x, grad_weight = _mxfp8_bwd_compiler_visible(grad_2d, x_2d, weight, key)
            else:
                grad_x, grad_weight = _mxfp8_linear_bwd_op(grad_2d, x_2d, weight, key)
            return grad_x.reshape(*leading, x.shape[-1]), grad_weight
        problem = MXFP8Problem(
            int(x_2d.shape[0]), int(weight.shape[0]), int(x_2d.shape[1])
        )
        if mode == "off" or torch.compiler.is_compiling():
            selected = _default_bwd_config(problem)
        else:
            from .bwd_autotune import (
                bwd_config_to_dict,
                bwd_config_from_dict,
                load_cached_mxfp8_bwd_config,
                tune_mxfp8_backward,
            )
            from .autotune.winners import (
                load_runtime_winner,
                runtime_winner_key,
                runtime_tuning_lock,
                save_runtime_winner,
            )

            winner_key = runtime_winner_key(
                "mxfp8_bwd", problem, device=x.device,
                variant=_bwd_measurement_variant(tuning_policy),
            )
            cached = load_runtime_winner(
                winner_key,
                bwd_config_from_dict,
                root=autotune_cache_dir,
                tuning_policy=tuning_policy if mode == 'balanced' else None, backward=True,
                rejection=lambda candidate: candidate.implementation_rejection(
                    problem
                ),
            )
            if cached is None and _allow_legacy_bwd(mode, tuning_policy):
                cached = load_cached_mxfp8_bwd_config(
                    problem,
                    device=x.device,
                    cache_dir=autotune_cache_dir,
                )
                if (cached is not None and cached.dw.backend == "cublas_bf16"
                        and not getattr(tuning_policy, "allow_bf16_dw", True)):
                    cached = None
            if cached is not None:
                selected = cached
            elif mode in ("balanced", "coordinate"):
                with runtime_tuning_lock(winner_key, root=autotune_cache_dir):
                    selected = load_runtime_winner(
                        winner_key,
                        bwd_config_from_dict,
                        root=autotune_cache_dir,
                        tuning_policy=tuning_policy if mode == 'balanced' else None, backward=True,
                        rejection=lambda candidate: (
                            candidate.implementation_rejection(problem)
                        ),
                    )
                    if selected is None:
                        policy = tuning_policy
                        if policy is None and mode == "balanced":
                            from .autotune.runtime import (
                                balanced_effort_policy,
                            )

                            policy = balanced_effort_policy()
                        from .autotune.runtime import run_runtime_tuner
                        result = run_runtime_tuner(tune_mxfp8_backward,
                            grad_2d,
                            x_2d,
                            weight,
                            policy=policy,
                            cache_dir=autotune_cache_dir,
                            initial=_default_bwd_config(problem),
                        )
                        selected = result.config
                        serialized = bwd_config_to_dict(selected)
                        save_runtime_winner(
                            winner_key,
                            serialized,
                            config_id=hashlib.sha256(
                                json.dumps(serialized, sort_keys=True).encode()
                            ).hexdigest()[:20],
                            root=autotune_cache_dir,
                            median_ms=result.median_ms,
                            tuning_evidence=result.tuning_evidence,
                            metadata={"source": "runtime_tuner"},
                        )
            else:
                selected = _default_bwd_config(problem)
    key = (
        _DEFAULT_BWD_KEY
        if selected == DEFAULT_MXFP8_BWD_CONFIG
        else _intern_bwd_config(selected)
    )
    grad_x, grad_weight = _mxfp8_linear_bwd_op(grad_2d, x_2d, weight, key)
    return grad_x.reshape(*leading, x.shape[-1]), grad_weight


__all__ = [
    "DEFAULT_MXFP8_BWD_CONFIG",
    "DEFAULT_FUSED_MXFP8_BWD_CONFIG",
    "MXFP8BwdConfig",
    "MXFP8BwdMatmulConfig",
    "mxfp8_linear_backward",
]
