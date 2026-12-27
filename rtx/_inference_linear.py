"""Shape-specific inference for the materialized SM120 linear paths."""

import math
import statistics
import time
from dataclasses import dataclass, replace

import torch
from torch import nn

from . import fp4, fp8
from ._managed import guard_submission, tuning_resources
from .configs.nvfp4 import NVFP4Problem
from .configs.pingpong import pingpong_config
from .kernels.mxfp8 import MXFP8Problem
from .optim._regional import pack
from .ptq import _release_async_packing_sources


@torch.library.custom_op("rtx::frozen_region_linear", mutates_args=(), device_types="cuda")
@guard_submission
def _regional(x: torch.Tensor, q: torch.Tensor, s: torch.Tensor, f: torch.Tensor, key: str) -> torch.Tensor:
    """Read immutable W factors directly. X scratch is private to this invocation."""
    c = fp4._resolve_forward_config(key)
    m, k = x.shape
    n = q.size(0)
    problem = NVFP4Problem(m, n, k)
    if (
        x.dtype != torch.bfloat16
        or q.shape != (n, k // 2)
        or q.dtype != torch.uint8
        or s.dtype != torch.float8_e4m3fn
        or s.shape != (n // 128, k // 128, 1024)
        or not c.weight_scale_region_rows
        or not c.x_scale_region_rows
        or f.dtype != torch.float32
        or f.shape != ((n + c.weight_scale_region_rows - 1) // c.weight_scale_region_rows,)
        or c.quant.scale_layout != "mma128"
        or c.gemm.mma_schedule != "pingpong"
        or c.rejection(problem)
        or any(t.device != x.device or not t.is_contiguous() for t in (x, q, s, f))
        or any(t.data_ptr() % 16 for t in (q, s))
    ):
        raise ValueError("Invalid frozen regional linear operands")
    with torch.cuda.device(x.device):
        a, b, g = pack(x, c, False)
        out = x.new_empty((m, n))
        fn = fp4.compile_nvfp4_jit_region_gemm(
            problem, c.gemm, c.x_scale_region_rows, c.weight_scale_region_rows, split_region_factors=True
        )
        fn(fp4._packed_fp4_view(a), fp4._packed_fp4_view(q), b, s, out, (g, f))
        return out


@_regional.register_fake
def _fake(x, q, s, f, key):
    return x.new_empty((x.size(0), q.size(0)))


class _Regional(nn.Module):
    def __init__(self, weight, config):
        super().__init__()
        for name, value in zip(("payload", "scales", "factors"), pack(weight, config, True), strict=True):
            self.register_buffer(name, value)
        self.key = fp4._intern_forward_config(config)

    def forward(self, x):
        return _regional(x, self.payload, self.scales, self.factors, self.key)


@dataclass(frozen=True)
class LinearChoice:
    """Measured packed/dynamic decision. Speedup is dynamic time / packed time."""

    packed: bool
    speedup: float | None
    groups: tuple[float, ...]
    trials: int


def _choice(groups, trials):
    if len(groups) != 4 or not all(math.isfinite(r) and r > 0 for r in groups):
        return LinearChoice(False, None, groups, trials)
    speedup = 1 / statistics.median(1 / r for r in groups)
    return LinearChoice(min(groups) >= 1.05, speedup, groups, trials)


class FrozenLinear(nn.Module):
    """Immutable eval snapshot, specialized to a single flattened token count."""

    def __init__(self, layer, m, choice):
        super().__init__()
        self.layer = layer
        self.tokens = m
        self.choice = choice
        self.in_features = (
            layer.in_features if not isinstance(layer, _Regional) else layer.payload.shape[1] * 2
        )
        self.out_features = (
            layer.out_features if not isinstance(layer, _Regional) else layer.payload.size(0)
        )
        self.eval()

    def forward(self, x):
        if torch.is_grad_enabled():
            raise RuntimeError("Use frozen linear under no_grad or inference_mode")
        if x.dtype != torch.bfloat16 or not x.is_contiguous():
            raise ValueError("Expected contiguous BF16 input")
        if x.ndim < 1 or x.shape[-1] != self.in_features or x.numel() != self.tokens * self.in_features:
            raise ValueError("Activation shape differs from the prepared projection")
        return self.layer(x.reshape(self.tokens, self.in_features)).reshape(
            *x.shape[:-1], self.out_features
        )


def _seed(layer, x):
    m, k = x.shape
    n = layer.out_features
    if isinstance(layer, fp8.MXFP8Linear):
        key = layer._prequant_config_key
        resolved = fp8._PREQUANT_AUTOTUNE_SELECTIONS.get((key, x.device.index, m, n, k), key)
        c = fp8._PREQUANT_CONFIGS.get(resolved)
        if c is None or c.gemm.scale_layout != "mma128":
            return None
        return replace(c, weight_quant=c.resolved_weight_quant(), quant_launches="separate")
    explicit = layer._region_geometry_explicit
    key = fp4._materialized_dynamic_config_key(
        NVFP4Problem(m, n, k),
        x.device,
        layer._materialized_request_key,
        "nvfp4_jit_row_region_fwd",
        layer.x_scale_region_rows if explicit else 0,
        layer.weight_scale_region_rows if explicit else 0,
    )
    c = fp4._resolve_forward_config(key)
    return c if c.quant.scale_layout == "mma128" and not c.programmatic_dependent_launch else None


def _configs(c, mx, n):
    # A packed W pins scale layout, rounding and region geometry. Only vary
    # the CTA traversal and X producer. Keep the original arithmetic policy.
    if c.gemm.mma_schedule == "pingpong":
        yield c
    for tile_k in [128] if mx else [256, 128]:
        for raster, swizzle in (("n", 2), ("m", 1), ("n", 1), ("n", n // 128)):
            if swizzle > 2 and (mx or tile_k != 256):
                continue
            gemm = pingpong_config(
                fp4=not mx,
                tile_k=tile_k,
                raster=raster,
                swizzle=swizzle,
                fragment=not mx and c.gemm.regional_scale_epilogue == "fragment_registers",
            )
            yield replace(c, gemm=gemm)


def _producers(c, mx):
    for warps in (8, 4, 16):
        if mx:
            for bits in (32, 8):
                yield replace(
                    c,
                    quant=replace(
                        c.quant,
                        quant_vec=8,
                        load_bits=128,
                        quant_store_bits=bits,
                        num_warps=warps,
                        native_scale_store="scalar",
                    ),
                )
        elif c.quant.values_per_lane == 8:
            for bits in (128, 64):
                yield replace(
                    c, quant=replace(c.quant, load_bits=bits, packed_store_bits=32, num_warps=warps)
                )


def _capture(fn, x):
    for _ in range(3):
        fn(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        y = fn(x)
    graph.replay()
    return graph, y


def _sample(graph, count):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(count):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / count


def _compare(a, b, count):
    ratios = []
    for order in ("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB"):
        times = {"A": [], "B": []}
        for arm in order:
            times[arm].append(_sample(a if arm == "A" else b, count))
        ratios.append(statistics.median(times["A"]) / statistics.median(times["B"]))
    return tuple(ratios)


@tuning_resources
def _search(layer, x, policy):
    from copy import deepcopy

    mx = isinstance(layer, fp8.MXFP8Linear)
    m, k = x.shape
    n = layer.out_features
    problem = (MXFP8Problem if mx else NVFP4Problem)(m, n, k)
    base, truth = _capture(layer, x)
    if not truth.isfinite().all():
        raise ValueError("Expected finite dynamic inference output")
    seed = _seed(layer, x)
    if seed is None:
        return FrozenLinear(deepcopy(layer).requires_grad_(False), m, _choice((), 0))
    count = max(policy.calls_per_sample, 8)
    # W is packed once. Every candidate consumes the very same payload.
    packed = layer.to_quantized_weight(prequant_config=seed) if mx else _Regional(layer.weight, seed)
    _release_async_packing_sources(list(packed.buffers()))

    def install(config):
        if mx:
            packed.prequant_config = config
        else:
            packed.key = fp4._intern_forward_config(config)

    best = None
    seen = set()
    start = time.monotonic()
    for phase in range(2):
        if phase and best is None:
            break
        options = _configs(seed, mx, n) if not phase else _producers(best[1], mx)
        for c in options:
            if len(seen) >= policy.max_trials or (seen and time.monotonic() - start >= policy.max_seconds):
                break
            if c in seen or c.rejection(problem):
                continue
            seen.add(c)
            install(c)
            g, y = _capture(packed, x)
            if not torch.equal(y, truth):
                continue
            score = statistics.median(_sample(g, count) for _ in range(max(3, policy.samples)))
            if best is None or score < best[0]:
                best = (score, c)
    groups = ()
    if best is not None:
        install(best[1])
        challenger, y = _capture(packed, x)
        if torch.equal(y, truth):
            groups = _compare(base, challenger, count)
    choice = _choice(groups, len(seen))
    winner = packed if choice.packed else deepcopy(layer).requires_grad_(False)
    return FrozenLinear(winner, m, choice)


def prepare_linear(layer, example, policy):
    if (
        type(layer) not in (fp4.NVFP4Linear, fp8.MXFP8Linear)
        or layer.weight_mode != "dynamic"
        or hasattr(layer, "_rtx_owned")
    ):
        raise TypeError("Expected a dynamic MXFP8Linear or NVFP4Linear")
    if isinstance(layer, fp4.NVFP4Linear) and layer.scaling != "jit_row_region":
        raise ValueError("Only JIT regional NVFP4 is supported")
    if (
        example.ndim < 1
        or example.shape[-1] != layer.in_features
        or not example.is_contiguous()
        or not example.is_cuda
        or example.device != layer.weight.device
        or example.dtype != torch.bfloat16
    ):
        raise ValueError("Expected BF16 CUDA input matching the projection")
    with torch.cuda.device(example.device):
        if torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare outside compilation and CUDA graph capture")
        if torch.cuda.get_device_capability() != (12, 0):
            raise ValueError("Expected SM120")
        x = example.detach().reshape(-1, layer.in_features)
        if min(*x.shape, layer.out_features) < 128 or any(v % 128 for v in (*x.shape, layer.out_features)):
            raise ValueError("Expected full 128-wide tiles")
        if not x.is_contiguous() or x.data_ptr() % 16:
            raise ValueError("Expected contiguous aligned example")
        caller = torch.cuda.current_stream()
        stream = torch.cuda.Stream()
        stream.wait_stream(caller)
        with torch.cuda.stream(stream):
            try:
                return _search(layer, x, policy)
            finally:
                stream.synchronize()
