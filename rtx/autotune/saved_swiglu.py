"""Bounded pre-capture search for the saved dense MXFP8 SwiGLU path."""

import time
from dataclasses import asdict, replace
from statistics import median

import torch

from ..experimental_mxfp8_glu import (
    ADJOINT_TILES,
    GATE_TILES,
    SavedSwiGLUSchedule,
    _check,
    saved_swiglu,
)
from .core import DiscreteKernelAdapter, KernelContext, stable_id
from .first_hit import FirstHitPolicy, tune_first_hit
from .legacy import DeviceFingerprint
from .measurement import capture_graph, measure_graph_batches
from .outcomes import TrialOutcome, raise_if_fatal_device_context_error
from .preparation_runtime import _warm_measurement_graph
from .store import JsonlTuningStore


def tune_saved_swiglu(
    x,
    gu,
    down,
    *,
    state="bf16",
    output_dir="autotune_results/saved_swiglu",
    max_trials=8,
    time_budget_s=30,
    progress=None,
):
    """Select a full training pair for one fixed preactivation format."""
    if torch.compiler.is_compiling() or not x.is_cuda or state not in ("bf16", "mxfp8"):
        raise ValueError(
            "Tune a CUDA SwiGLU with bf16 or mxfp8 state before compilation"
        )
    dims = _check(x.view(-1, x.shape[-1]), gu, down)
    candidates = [SavedSwiGLUSchedule(f, b) for f in GATE_TILES for b in ADJOINT_TILES]
    with torch.cuda.device(x.device), torch.enable_grad():
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("Tune before CUDA graph capture")
        ctx = KernelContext(
            "saved_swiglu",
            1,
            {
                "shape": list(dims),
                "state": state,
                "phase": "training",
                "execution": "eager_graph",
            },
            device=DeviceFingerprint.current(x.device).as_dict(),
        )
        stream = torch.cuda.Stream(device=x.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.random.fork_rng(devices=[x.device]):
            args = tuple(t.detach().requires_grad_() for t in (x, gu, down))
            expected = dy = None

            def run(plan):
                y = saved_swiglu(*args, state=state, schedule=plan)
                return y.detach(), *torch.autograd.grad(y, args, dy)

            def evaluate(plan):
                nonlocal expected, dy
                if expected is None:
                    torch.cuda.manual_seed(711)
                    dy = torch.randn(
                        (*x.shape[:-1], down.shape[0]), dtype=x.dtype, device=x.device
                    )
                    expected = run(SavedSwiGLUSchedule("base", "separate"))
                start = time.monotonic()
                try:
                    got = run(plan)
                    if not all(
                        torch.equal(a, b) and torch.isfinite(a).all()
                        for a, b in zip(got, expected, strict=True)
                    ):
                        return TrialOutcome(
                            "correctness_error",
                            error="Mismatch with separate saved derivative",
                        )
                    graph = torch.cuda.CUDAGraph()
                    with capture_graph(graph, stream):
                        replay = run(plan)
                    compile_ms = (time.monotonic() - start) * 1000
                    _warm_measurement_graph(graph)
                    times, metadata = measure_graph_batches(
                        graph, samples=7, calls_per_sample=3, device=x.device
                    )
                    if not all(
                        torch.equal(a, b) for a, b in zip(replay, expected, strict=True)
                    ):
                        return TrialOutcome(
                            "correctness_error", error="Mismatch during replay"
                        )
                    return TrialOutcome(
                        "ok",
                        median_ms=median(times),
                        timings_ms=times,
                        compile_ms=compile_ms,
                        metadata=metadata,
                    )
                except Exception as exc:  # noqa: BLE001 - record compiler failures per trial
                    raise_if_fatal_device_context_error(exc)
                    return TrialOutcome("runtime_error", error=str(exc))

            adapter = DiscreteKernelAdapter(
                context=ctx,
                initial_config=candidates[0],
                axes={"gate_tile": GATE_TILES, "tile": ADJOINT_TILES},
                config_id_fn=lambda c: stable_id(asdict(c)),
                serialize_fn=asdict,
                deserialize_fn=lambda d: SavedSwiGLUSchedule(**d),
                update_fn=lambda c, k, v: replace(c, **{k: v}),
                evaluator=evaluate,
                rejection_fn=lambda c: None,
            )
            result = tune_first_hit(
                adapter,
                JsonlTuningStore(output_dir),
                candidates,
                policy=FirstHitPolicy(max_trials=max_trials, seconds=time_budget_s),
                progress=progress,
            )
            stream.synchronize()
            return result
