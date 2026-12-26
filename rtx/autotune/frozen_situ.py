"""First-hit graph timing of packed SiTU inference with fixed assignments."""

from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from statistics import median
from time import monotonic

import torch

from .._frozen_situ import ForwardPlan
from .._short_bank import MAX_SHORT_SLOTS, SHORT_GATES
from .core import DiscreteKernelAdapter, KernelContext, stable_id
from .first_hit import FirstHitPolicy, tune_first_hit
from .legacy import DeviceFingerprint, default_cache_dir
from .measurement import capture_graph, measure_graph_batches
from .outcomes import TrialOutcome, raise_if_fatal_device_context_error
from .preparation_runtime import _warm_measurement_graph
from .runtime import run_runtime_tuner
from .store import JsonlTuningStore


def select_plan(module, args, plans, pools, policy, cache_dir):
    x, ids, _, inv = args
    inline = [p.gate for p in plans if p.gate.startswith("inline_")]
    return select_frozen(
        module,
        args,
        plans,
        policy,
        cache_dir,
        "frozen_situ_experts",
        {
            "shape": [*x.shape, *ids.shape, inv.shape[1], getattr(module, "h", 128)],
            "pools": pools,
            **({"inline_situ_v1": inline} if inline else {}),
            **(
                {"short_slots": 16 if ids.shape[1] <= 16 else MAX_SHORT_SLOTS}
                if any(p.gate in SHORT_GATES for p in plans)
                else {}
            ),
            **(
                {"direct_input": True}
                if any(p.gate == "short_direct" for p in plans)
                else {}
            ),
            "precision": "nvfp4_fixed_2m10_square_weights_46"
            if getattr(module, "fixed_weight_scale", False)
            else "nvfp4_square_weights_46"
            if getattr(module, "square_weights", True)
            else "nvfp4_row_weights_46",
        },
        reference_plan=ForwardPlan(),
    )


@dataclass(frozen=True)
class _Reuse:
    enabled: bool | str


def select_reuse(module, args, pools, route, dense):
    """Compare the complete frozen bank paths on identical assignments."""
    x, ids, _, inv = args
    bank = module.routed

    def run(x, ids, weights, inv, choice):
        return module._combine(x, ids, weights, inv, route, dense, choice.enabled)

    plans = (_Reuse(False), _Reuse(True))
    extra = {}
    if (
        route.gate.startswith("inline_")
        and x.shape[0] <= 1024
        and x.shape[0] % 128 == 0
    ):
        from .._inline_situ import SHARING

        if SHARING:
            plans = (_Reuse(False), *(_Reuse(k) for k in SHARING), _Reuse(True))
            extra = {"inline_sharing_v1": list(SHARING)}

    chosen = select_frozen(
        run,
        args,
        plans,
        module.policy,
        module.cache_dir,
        "frozen_situ_input",
        {
            "shape": [*x.shape, *ids.shape, inv.shape[1], bank.h],
            "shared": [s.h for s in module.shared],
            "pools": pools,
            "square_weights": bank.square_weights,
            **({"fixed_weight_scale": True} if bank.fixed_weight_scale else {}),
            "routed_plan": asdict(route),
            "dense_plan": asdict(dense),
            **extra,
        },
        reference_plan=plans[0],
    )
    return chosen.enabled


def select_frozen(
    module, args, plans, policy, cache_dir, family, workload, *, reference_plan
):
    """Time only candidates that reproduce the reference before and after capture."""
    x = args[0]
    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm up frozen SiTU before graph capture")
        context = KernelContext(
            family,
            3 if family == "frozen_situ_experts" else 2,
            {**workload, "phase": "inference", "execution": "eager_graph"},
            device=DeviceFingerprint.current(x.device).as_dict(),
        )
        stream = torch.cuda.Stream(device=x.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            reference = None

            def evaluate(plan):
                nonlocal reference
                start = monotonic()
                try:
                    if reference is None:
                        reference = module(*args, reference_plan)
                    actual = module(*args, plan)
                    if (
                        not torch.equal(reference, actual)
                        or not torch.isfinite(actual).all()
                    ):
                        return TrialOutcome(
                            "correctness_error", error="Frozen SiTU output mismatch"
                        )
                    graph = torch.cuda.CUDAGraph()
                    copies = 4 if "inline_sharing_v1" in workload else 1
                    with capture_graph(graph, stream):
                        for _ in range(copies):
                            out = module(*args, plan)
                    compile_ms = 1000 * (monotonic() - start)
                    _warm_measurement_graph(graph)
                    times, metadata = measure_graph_batches(
                        graph,
                        samples=policy.samples,
                        calls_per_sample=policy.calls_per_sample,
                        steps_per_replay=copies,
                        device=x.device,
                    )
                    if not torch.equal(reference, out):
                        return TrialOutcome(
                            "correctness_error", error="Frozen SiTU replay mismatch"
                        )
                    return TrialOutcome(
                        "ok",
                        # Eager and graph replay both matched the finite reference.
                        # A noisy run can now retain its checked initial schedule.
                        max_abs_error=0.0,
                        median_ms=median(times),
                        timings_ms=times,
                        compile_ms=compile_ms,
                        metadata=metadata,
                    )
                except Exception as exc:  # noqa: BLE001 - isolate invalid compiler candidates
                    raise_if_fatal_device_context_error(exc)
                    return TrialOutcome("runtime_error", error=str(exc))

            adapter = DiscreteKernelAdapter(
                context=context,
                initial_config=plans[0],
                axes={
                    k: tuple(dict.fromkeys(getattr(p, k) for p in plans))
                    for k in (f.name for f in fields(plans[0]))
                },
                config_id_fn=lambda p: stable_id(asdict(p)),
                serialize_fn=asdict,
                deserialize_fn=lambda d: type(plans[0])(**d),
                update_fn=lambda p, k, v: replace(p, **{k: v}),
                evaluator=evaluate,
                rejection_fn=lambda p: None if p in plans else "Invalid inference plan",
            )
            root = Path(cache_dir) if cache_dir is not None else default_cache_dir()
            try:
                result = run_runtime_tuner(
                    tune_first_hit,
                    adapter,
                    JsonlTuningStore(root / "frozen_situ"),
                    plans,
                    policy=FirstHitPolicy(
                        max_trials=min(len(plans), policy.max_trials),
                        seconds=policy.max_seconds,
                    ),
                    refine=policy.cache_behavior == "refine",
                )
                return result.config
            finally:
                stream.synchronize()
