"""Pre-capture schedule tuning for experimental MS-EDEN projections."""

from dataclasses import asdict, dataclass, replace
from functools import partial
from itertools import product
from statistics import median
from time import monotonic

import torch

from ..configs.projection_pipeline import PREFIX, Pipeline
from ..experimental_eden_projection import eden_projection
from .core import DiscreteKernelAdapter, KernelContext, stable_id
from .first_hit import FirstHitPolicy, tune_first_hit
from .legacy import DeviceFingerprint
from .measurement import capture_graph, measure_graph_batches
from .orchestrator import NoEligibleTimingError
from .outcomes import TrialOutcome, raise_if_fatal_device_context_error
from .preparation_runtime import _warm_measurement_graph
from .store import JsonlTuningStore


@dataclass(frozen=True)
class ProjectionSchedule:
    k128: bool = True
    joint_dy: bool = True
    dw_tile: str = ""
    join: bool = True
    fused_peaks: bool = False
    wide_store: bool = False


def _plans(m, d, n, sms):
    # One dW output per (output channel, input channel). Start near one
    # wave, then vary the grid independently of the two partner transforms.
    tiles = sorted(
        ("64x128", "64x64", ""),
        key=lambda tile: abs(
            n * d // {"64x64": 4096, "64x128": 8192, "": 16384}[tile] - sms
        ),
    )
    if n * d // 8192 >= sms * 2 // 5 and n * d // 16384 < sms:
        tiles.remove("64x128")
        tiles.insert(0, "64x128")
    opening = ProjectionSchedule(dw_tile=tiles[0])
    seed = [
        opening,
        replace(opening, fused_peaks=True),
        *(replace(opening, dw_tile=t) for t in tiles[1:]),
        replace(opening, join=False),
    ]
    k_choices = (True, False) if any(size % 256 == 0 for size in (n, d, m)) else (True,)
    wide = d % 256 == 0
    if wide and m * n // 16384 > sms:
        # Compare the two K256 output pipelines against the same backward.
        full = replace(opening, k128=False, fused_peaks=True)
        seed[2:2] = [full, replace(full, wide_store=True)]
    # When full dW tiles fill at least half a wave and splitting them
    # needs a second wave, test both peak estimators on the full grid.
    if n * d // 8192 > sms and n * d // 16384 < sms:
        seed.insert(4, replace(opening, dw_tile="", fused_peaks=True))
    axes = {
        "k128": k_choices,
        "joint_dy": (True, False),
        "dw_tile": tuple(tiles),
        "join": (True, False),
        "fused_peaks": (False, True),
        "wide_store": (False, True) if wide else (False,),
    }
    plans = [ProjectionSchedule(*values) for values in product(*axes.values())]
    return axes, tuple(
        dict.fromkeys(
            p
            for p in [*seed, *plans]
            if (p.joint_dy or not p.fused_peaks) and not (p.k128 and p.wide_store)
        )
    )


@dataclass(frozen=True)
class DirectSchedule:
    prepack: bool = False
    fwd: str = "plain"
    dx: str = "plain"
    dw: str = "64x128"
    parallel: str = "serial"


def _full_n_candidate(m, d, n):
    # At least two output tiles and enough work for a persistent grid.
    return d % 256 == 0 and n >= 256 and m * n >= 4096 * 512


def _direct_plans(m, d, n, sms, prepack, *, sm120=True, allow_split_k=False):
    from ..experimental_direct_projection import (
        _COOPERATIVE,
        _HANDOFF,
        _handoff_eligible,
        _split_rows,
    )

    def stores(k):
        return ("plain", "projection_wide", "k256") if k % 256 == 0 else ("plain",)

    saves = (False, True) if prepack is None else (prepack,)
    first = _plans(m, d, n, sms)[1][0].dw_tile or "plain"
    tiles = tuple(dict.fromkeys((first, "64x128", "64x64", "plain")))
    axes = {
        "prepack": saves,
        "fwd": stores(d) + (("k256_full_n",) if _full_n_candidate(m, d, n) else ()),
        "dx": stores(n),
        "dw": tiles + (("k256",) if m % 256 == 0 else ()),
        "parallel": ("serial", "dw_first", "dx_first"),
    }
    # Compare both retention strategies before touching unrelated GEMM tiles.
    # The wider store has independent eligibility in forward and dX.
    seed = []
    # A short dW grid can occupy SMs while the main dX grid runs.
    # Try both dispatch orders against the same forward pack and tiles.
    opening = DirectSchedule(prepack=saves[0], dw=first)
    if n * d // 8192 < sms:
        seed.extend([opening, replace(opening, parallel="dw_first")])
        if len(saves) > 1:
            seed.extend(
                [
                    replace(opening, prepack=True),
                    replace(opening, prepack=True, parallel="dw_first"),
                ]
            )
        if d % 256 == 0:
            wide = replace(opening, fwd="projection_wide")
            seed.extend([wide, replace(wide, parallel="dw_first")])
            if n % 256 == 0 and m * n // 16384 > sms:
                seed.append(replace(wide, dx="projection_wide", parallel="dw_first"))
        seed.append(replace(opening, parallel="dx_first"))
        seed.append(replace(opening, dw=tiles[1], parallel="dw_first"))
    for fwd, dx, dw in (
        ("plain", "plain", first),
        ("projection_wide", "plain", first),
        ("projection_wide", "projection_wide", first),
        ("plain", "plain", tiles[1]),
        ("plain", "projection_wide", first),
        ("k256", "k256", first),
        ("plain", "plain", tiles[2]),
    ):
        if fwd in axes["fwd"] and dx in axes["dx"]:
            seed.extend(DirectSchedule(save, fwd, dx, dw) for save in saves)
    partner = "dw_first" if n * d // 8192 < sms else "serial"
    if "k256_full_n" in axes["fwd"]:
        # Hold retention and backward fixed while comparing the two K256
        # rasters. Both should be reachable even at the quick effort.
        # For expanding projections the best order can depend on whether
        # forward writes the column packs. Keep wide stores in the first
        # eight for square and contracting projections.
        seed[2:2] = [
            replace(opening, fwd=fwd, parallel=partner, prepack=save)
            for save in (saves if n > d else saves[:1])
            for fwd in ("k256_full_n", "k256")
        ]
    if False in saves and _split_rows(m, d, n):
        axes["fwd"] += ("k256_split",)
        seed.insert(4, replace(opening, fwd="k256_split", parallel=partner))
    if sm120 and False in saves and _handoff_eligible(m, d, n, sms):
        axes["fwd"] += tuple(_HANDOFF)
        # Compare the same gradient products and BF16 saves before the
        # first-hit budget branches into different backward schedules.
        seed[2:2] = [replace(opening, fwd=key, parallel=partner) for key in _HANDOFF]
    if sm120 and _handoff_eligible(m, n, d, sms):
        axes["dx"] += tuple(_COOPERATIVE)
        # Keep the same early forward and dW controls. With one wave the
        # larger math group can give dX more parallel work per output tile.
        fwd = "handoff_4" if "handoff_4" in axes["fwd"] else "plain"
        seed[4:4] = [
            replace(opening, fwd=fwd, dx=key, parallel=partner) for key in _COOPERATIVE
        ]
    # Preserve a wide-store control when either wave pushes it out of the first eight.
    if (
        ("handoff_4" in axes["fwd"] or "coop_4" in axes["dx"])
        and "projection_wide" in axes["fwd"]
        and not any(p.fwd == "projection_wide" for p in seed[:8])
    ):
        seed.insert(7, replace(opening, fwd="projection_wide", parallel=partner))
    if sm120 and True in saves and _handoff_eligible(m, d, n, sms):
        axes["fwd"] += tuple(_COOPERATIVE)
        seed[8:8] = [
            replace(opening, prepack=True, fwd=key, parallel=partner)
            for key in _COOPERATIVE
        ]
    if allow_split_k:
        from ..experimental_situ_eden import _SPLIT_DW

        splits = [
            name
            for name, (_, parts) in _SPLIT_DW.items()
            if m % (128 * parts) == 0 and n * d * parts < 2**31
        ]
        axes["dw"] += tuple(splits)
        if splits:
            # Start near a full wave and compare against the same dX order.
            def distance(key):
                (rows, cols), parts = _SPLIT_DW[key]
                return abs(n * d * parts // (rows * cols) - sms), abs(parts - 4)

            best = sorted(splits, key=distance)[:2]
            seed[2:2] = [
                replace(opening, dw=tile, parallel="dw_first") for tile in best
            ]
    plans = (
        DirectSchedule(*values)
        for values in product(*axes.values())
        if not (values[0] and values[1] in ("k256_split", *_HANDOFF))
        and not (not values[0] and values[1] in _COOPERATIVE)
    )
    return axes, tuple(dict.fromkeys([*seed, *plans]))


def _forward_only(axes, plans):
    # Score each distinct forward once. Never select a gradient tile or
    # stream order from a measurement that omitted the backward kernels.
    opening = plans[0]
    choices = tuple(
        dict.fromkeys(replace(opening, prepack=p.prepack, fwd=p.fwd) for p in plans)
    )
    # Cover the one-wave producer/consumer schedules in small budgets.
    choices = tuple(
        sorted(choices, key=lambda p: not p.fwd.startswith(("coop_", "handoff_")))
    )
    return {
        k: values if k in ("fwd", "prepack") else (getattr(opening, k),)
        for k, values in axes.items()
    }, choices


def _pin_forward(axes, plans, fwd):
    # Forward and backward schedules are independent within a save policy.
    # Project the early trials onto the pinned tile, preserving their order.
    if fwd not in axes["fwd"]:
        raise ValueError("Unsupported pinned forward schedule")
    legal = set(plans)
    choices = tuple(
        dict.fromkeys(q for p in plans if (q := replace(p, fwd=fwd)) in legal)
    )
    if not choices:
        raise ValueError("Unsupported pinned forward schedule")
    if "coop_3" in axes["dx"]:
        controls = [
            replace(choices[0], dx=dx, parallel="dw_first")
            for dx in ("plain", "coop_3", "coop_4")
        ]
        choices = tuple(dict.fromkeys([*controls, *choices]))
    return {**axes, "fwd": (fwd,)}, choices


def tune_direct_projection(
    x,
    weight,
    *,
    prepack=None,
    dx_fit="standard",
    allow_split_k=False,
    pipeline_search=False,
    objective="training",
    fixed_fwd=None,
    output_dir="autotune_results/direct_projection",
    max_trials=8,
    time_budget_s=90.0,
    progress=None,
    refine=False,
):
    """Tune direct_projection with fixed reduction order by default.

    Enable pipeline_search to explore SM120 K512 pack, copy, ring, math
    and epilogue schedules for BF16 saves. Increase max_trials with refine=True
    to extend a cache. Other shapes and saved columns retain their own search.
    Extending a backward search prioritizes one fresh timing if every stable
    repeat beat the incumbent but their combined timing drifted.
    None compares BF16 saves and saved columns at four trials and above.
    Pin True for saved columns or False for BF16 saves. Forward tiles and
    gradient schedules are tuned independently within each policy. A new
    save policy must win joint time and help matched backward. With
    objective="forward", still check both gradients but only time forward.
    Use prepack=False to exclude preparation of backward columns.
    Pass the winning fwd as fixed_fwd with the same explicit prepack value
    to search gradient schedules without changing the forward path.
    dx_fit fixes the input-gradient arithmetic across all candidates.
    allow_split_k opts into alternative dW summation orders. Each partition
    uses four bytes of temporary storage per weight.
    """
    from .._eden_dx_fit import check_policy

    check_policy(dx_fit, weight)
    if type(allow_split_k) is not bool:
        raise ValueError("Expected bool allow_split_k")
    if type(pipeline_search) is not bool:
        raise ValueError("Expected a Boolean pipeline_search")
    if prepack is not None and type(prepack) is not bool:
        raise ValueError("Expected a Boolean prepack option or None")
    if objective not in ("training", "forward"):
        raise ValueError("Expected objective='training' or 'forward'")
    if fixed_fwd is not None and (
        not isinstance(fixed_fwd, str) or prepack is None or objective != "training"
    ):
        raise ValueError(
            "Pinning forward requires a training objective and explicit prepack"
        )
    from .projection_phases import tune_phases

    def search(phase, saved, count, seconds, directory, fwd=None, check=None):
        started = monotonic()
        for attempt in range(2):
            try:
                return _tune(
                    x,
                    weight,
                    "fixed",
                    directory,
                    count,
                    seconds,
                    progress,
                    refine and check is None,
                    True,
                    saved,
                    objective=phase,
                    fixed_fwd=fwd,
                    check=check,
                    pipeline_search=pipeline_search,
                    dx_fit=dx_fit,
                    allow_split_k=allow_split_k and phase != "forward",
                )
            except NoEligibleTimingError:
                # One proposal can exhaust a short phase if clocks move
                # between its first timing and confirmation. Only unstable
                # successful records are retryable in the orchestrator.
                seconds -= monotonic() - started
                if attempt or count != 1 or seconds <= 0:
                    raise

    if objective == "forward":
        return search("forward", prepack, max_trials, time_budget_s, output_dir)
    if max_trials == 1:
        # Measure the single complete control with no retention trade-off.
        return search(
            "training", bool(prepack), 1, time_budget_s, output_dir, fixed_fwd
        )
    # The actual forward axis can be shorter than a large effort budget.
    # Redistribute unused trials to the gradient search.
    count = 1
    if x.is_cuda and x.ndim >= 2 and weight.ndim == 2 and x.shape[-1]:
        props = torch.cuda.get_device_properties(x.device)
        n, d = weight.shape
        if d and min(n, d) >= 128:
            count = len(
                _direct_plans(
                    x.numel() // d,
                    d,
                    n,
                    props.multi_processor_count,
                    bool(prepack),
                    sm120=(props.major, props.minor) == (12, 0),
                )[0]["fwd"]
            )
    if (
        pipeline_search
        and prepack is not True
        and weight.ndim == 2
        and weight.shape[1] == 512
    ):
        count = max(count, max_trials)
    return tune_phases(
        search,
        output_dir=output_dir,
        prepack=prepack,
        max_trials=max_trials,
        seconds=time_budget_s,
        forward_count=count,
        fixed_fwd=fixed_fwd,
    )


def tune_eden_projection(
    x,
    weight,
    *,
    packing="separate",
    output_dir="autotune_results/eden_projection",
    max_trials=8,
    time_budget_s=90.0,
    progress=None,
    refine=False,
):
    """Time both gradients and forward together before compile or capture.

    Pass packing unchanged and unpack dataclasses.asdict(result.config) into
    eden_projection. Numerical policy is fixed throughout each search.
    """
    return _tune(
        x,
        weight,
        packing,
        output_dir,
        max_trials,
        time_budget_s,
        progress,
        refine,
        False,
        None,
    )


def _matches(actual, expected, split):
    if not split:
        return all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
    y, dx, dw = actual
    ref_y, ref_dx, ref_dw = expected
    if not torch.equal(y, ref_y) or not torch.equal(dx, ref_dx):
        return False
    ref = ref_dw.float()
    return bool((dw.float() - ref).norm() <= 0.005 * ref.norm())


def _tune(
    x,
    weight,
    packing,
    output_dir,
    max_trials,
    time_budget_s,
    progress,
    refine,
    direct,
    prepack,
    *,
    objective="training",
    fixed_fwd=None,
    check=None,
    pipeline_search=False,
    dx_fit="standard",
    allow_split_k=False,
):
    if (
        torch.compiler.is_compiling()
        or not x.is_cuda
        or torch.is_inference_mode_enabled()
    ):
        raise ValueError("Tune before compilation on CUDA outside inference mode")
    if (
        x.ndim < 2
        or weight.ndim != 2
        or x.shape[-1] != weight.shape[1]
        or not x.shape[-1]
    ):
        raise ValueError("Expected compatible projection shapes")
    if (
        x.device != weight.device
        or x.dtype != torch.bfloat16
        or weight.dtype != x.dtype
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or packing not in ("separate", "joint", "fixed")
    ):
        raise ValueError(
            "Expected contiguous CUDA BF16 matrices and a projection packing policy"
        )
    n, d = weight.shape
    m = x.numel() // d
    if (
        min(m, n, d) < 1
        or any(t % 128 for t in (m, d, n))
        or max(m * d, n * d, m * n) >= 2**31
    ):
        raise ValueError("Expected aligned projection with 32-bit indexing")
    with torch.cuda.device(x.device), torch.enable_grad():
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Tune before capture")
        version = 7 if direct else 2
        props = torch.cuda.get_device_properties(x.device)
        sms = props.multi_processor_count
        sm120 = (props.major, props.minor) == (12, 0)
        pinned = check.fwd if check is not None else fixed_fwd
        dynamic = (
            direct
            and sm120
            and d == 512
            and prepack is not True
            and pipeline_search
            and objective == "forward"
        )
        if (
            pinned is not None
            and pinned.startswith(PREFIX)
            and (
                prepack is not False
                or not sm120
                or d != 512
                or not Pipeline.parse(pinned).legal(m, n, sms)
            )
        ):
            raise ValueError("Invalid pinned projection pipeline")
        # One small projection per graph can put several schedules on the
        # same replay latency plateau. Amortize the launch across fresh packs.
        steps = 4 if direct and max(m * d, n * d, m * n) <= 2**22 else 1
        if dynamic and (m, n) == (4096, 512) and sms >= 128:
            version = 9
        ctx = KernelContext(
            "direct_projection" if direct else "eden_projection",
            version,
            {
                "shape": [m, d, n],
                "packing": packing,
                "rotation_size": 0 if direct else 16,
                **({"prepack": prepack} if direct else {}),
                **({"dx_fit": dx_fit} if dx_fit != "standard" else {}),
                **({"allow_split_k": True} if allow_split_k else {}),
                "phase": objective,
                **({"pipeline": "v1", "m": m, "n": n, "k": d} if dynamic else {}),
                **({"verified_plan": asdict(check)} if check is not None else {}),
                **({"fixed_fwd": fixed_fwd} if fixed_fwd is not None else {}),
                **({"steps_per_replay": steps} if direct else {}),
                "execution": "eager_graph",
            },
            device=DeviceFingerprint.current(x.device).as_dict(),
        )
        if direct:
            from ..experimental_direct_projection import direct_projection

            if dx_fit != "standard":
                from .._eden_dx_fit import project

                direct_projection = partial(project, dx_fit=dx_fit)

            axes, plans = _direct_plans(
                m, d, n, sms, prepack, sm120=sm120, allow_split_k=allow_split_k
            )
            if pinned is not None and pinned.startswith(PREFIX):
                axes = {**axes, "fwd": (pinned,)}
                plans = tuple(dict.fromkeys(replace(p, fwd=pinned) for p in plans))
            if check is not None:
                if check not in plans:
                    raise ValueError("Invalid finalist")
                plans = (check,)
            elif objective == "forward":
                axes, plans = _forward_only(axes, plans)
                if dynamic:
                    from .projection_pipeline import (
                        eligible,
                        expand,
                        features,
                        tune_pipeline,
                    )

                    axes, plans = expand(axes, plans, m, n, sms, max_trials)
            elif fixed_fwd is not None:
                axes, plans = _pin_forward(axes, plans, fixed_fwd)
            if objective == "training":
                # Only a single control or a complete finalist is eligible.
                plans = plans[:1]
            reference = DirectSchedule(prepack=True)
            schedule = DirectSchedule
        else:
            axes, plans = _plans(m, d, n, sms)
            reference = ProjectionSchedule(join=False, joint_dy=False)
            schedule = ProjectionSchedule
        stream = torch.cuda.Stream(device=x.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.random.fork_rng(devices=[x.device]):
            args = tuple(t.detach().requires_grad_() for t in (x.view(m, d), weight))
            dy = expected = state = None

            def run(plan, *, gradients=True):
                if direct:
                    y = direct_projection(*args, **asdict(plan))
                else:
                    y = eden_projection(*args, packing=packing, **asdict(plan))
                if not gradients:
                    return (y.detach(),)
                return y.detach(), *torch.autograd.grad(y, args, dy)

            def evaluate(plan):
                nonlocal dy, expected, state
                if expected is None:
                    torch.cuda.manual_seed(711)
                    dy = torch.randn(m, n, device=x.device, dtype=x.dtype)
                    state = torch.cuda.get_rng_state(x.device)
                    expected = run(reference)
                start = monotonic()
                try:
                    torch.cuda.set_rng_state(state, x.device)
                    actual = run(plan)
                    if not _matches(
                        actual,
                        expected,
                        direct and allow_split_k and "_split" in plan.dw,
                    ):
                        return TrialOutcome(
                            "correctness_error",
                            error="Projection or gradient mismatch with identical draws",
                        )
                    graph = torch.cuda.CUDAGraph()
                    if objective == "backward":
                        # Keep the saved tensors live across all replays. The
                        # forward launches are outside this graph and timing.
                        y = direct_projection(*args, **asdict(plan))
                        with capture_graph(graph, stream):
                            for _ in range(steps):
                                outputs = torch.autograd.grad(
                                    y, args, dy, retain_graph=True
                                )
                    else:
                        with capture_graph(graph, stream):
                            for _ in range(steps):
                                outputs = run(plan, gradients=objective == "training")
                    compile_ms = 1000 * (monotonic() - start)
                    _warm_measurement_graph(graph)
                    times, meta = measure_graph_batches(
                        graph,
                        samples=7,
                        calls_per_sample=4,
                        device=x.device,
                        steps_per_replay=steps,
                    )
                    if objective == "forward" and not torch.equal(
                        outputs[0], expected[0]
                    ):
                        return TrialOutcome(
                            "correctness_error", error="Projection replay mismatch"
                        )
                    if not all(torch.isfinite(t).all() for t in outputs):
                        return TrialOutcome(
                            "correctness_error", error="Nonfinite projection replay"
                        )
                    return TrialOutcome(
                        "ok",
                        median_ms=median(times),
                        timings_ms=times,
                        compile_ms=compile_ms,
                        metadata=meta,
                    )
                except Exception as exc:  # noqa: BLE001 - isolate failed schedules while propagating device faults
                    raise_if_fatal_device_context_error(exc)
                    return TrialOutcome("runtime_error", error=str(exc))

            adapter = DiscreteKernelAdapter(
                context=ctx,
                initial_config=plans[0],
                axes=axes,
                config_id_fn=lambda p: stable_id(asdict(p)),
                serialize_fn=asdict,
                deserialize_fn=lambda d: schedule(**d),
                update_fn=lambda p, k, v: replace(p, **{k: v}),
                evaluator=evaluate,
                rejection_fn=lambda p: (
                    None
                    if (eligible(p, plans, m, n, sms) if dynamic else p in plans)
                    else "Unsupported projection schedule"
                ),
                extra_features_fn=features if dynamic else None,
            )
            try:
                tune = tune_pipeline if dynamic else tune_first_hit
                return tune(
                    adapter,
                    JsonlTuningStore(output_dir),
                    plans,
                    policy=FirstHitPolicy(
                        max_trials=max_trials,
                        seconds=time_budget_s,
                        retry_drift=direct and objective == "backward",
                    ),
                    progress=progress,
                    refine=refine,
                )
            finally:
                stream.synchronize()
