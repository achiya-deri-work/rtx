"""Pre-capture training schedule selection for the experimental dense SiTU path."""

import time
from dataclasses import asdict, replace
from statistics import median

import torch

from ..experimental_situ_eden import (
    _JOINED,
    _JOINT_TILES,
    _PACK_GRIDS,
    _SPLIT_DW,
    SiTUSchedule,
    _arguments,
    _hidden_panel_rows,
    situ_eden,
)
from .core import DiscreteKernelAdapter, KernelContext, stable_id
from .first_hit import cached_first_hit
from .legacy import DeviceFingerprint
from .measurement import capture_graph, measure_graph_batches
from .outcomes import TrialOutcome, raise_if_fatal_device_context_error
from .preparation_runtime import _warm_measurement_graph
from .recipes import HybridTuningPolicy, make_hybrid_autotuner
from .store import JsonlTuningStore


def _preparation_choices(m, k, h, o, sm_count):
    # The two dW partners reduce along tokens. The dX partners reduce
    # along hidden or output channels. Count their CTA grids separately.
    def tile(elements):
        if elements < sm_count * 2048:
            return "8x8"
        if elements >= sm_count * 32768:
            return "32x16"
        return "16x16"

    return {
        "z_tile": tile(m * h),
        "down_tile": tile(o * h),
        "gu_tile": tile(2 * h * k),
        "x_tile": tile(m * k),
        "dy_tile": tile(m * o),
    }


def _search_space(
    m,
    k,
    h,
    o,
    sm_count,
    batch_draws,
    alpha=0.5,
    rotation_size=128,
    *,
    allow_split_k=False,
):
    if type(allow_split_k) is not bool:
        raise ValueError("Expected bool allow_split_k")
    short = rotation_size == 16
    if (
        type(rotation_size) is not int
        or rotation_size not in (16, 128)
        or (short and not batch_draws)
    ):
        raise ValueError("Use RHT128 or RHT16 with batched draws")
    # Try a coupled layout change in one trial. Individual operands remain
    # independent coordinates for longer searches.
    tiles = _preparation_choices(m, k, h, o, sm_count)
    sparse = m * h // 16384 < sm_count
    paths = (
        ("strips", "wide_refine", "wide_bank", "wide", "fused")
        if sparse
        else ("wide_refine", "wide_bank", "wide", "fused")
    )

    if short:
        # Both directions reuse one derivative tile. Compare the fused
        # alternative first on compute-heavy shapes.
        paths = (
            ("paired", "wide_refine") if k <= 768 else ("wide_refine", "paired")
        ) + ("strips_wide", "wide_bank")

    # K128 half tiles keep full native scale blocks. Extra scale traffic
    # pays off mainly when the 128x128 grid leaves SMs without work.
    def dw_choices(elements):
        blocks = elements // 16384
        if blocks * 6 <= sm_count:
            return ("64x64", "64x128", "")
        if blocks * 2 <= sm_count:
            return ("64x128", "")
        return ("",)

    down = dw_choices(o * h)
    gu = dw_choices(2 * h * k)
    # The second group only gets a turn once the grid exceeds one wave.
    # Longer reductions can cover the epilogue of the previous tile.
    gate_blocks = m * (2 * h) // 16384
    alternate = gate_blocks > sm_count and k >= 2048
    gate_path = "pingpong" if gate_blocks >= 2 * sm_count and k >= 3072 else "tma"
    joint_peaks = alpha in (0, 0.5, 1)
    prior = SiTUSchedule(
        batch_draws=batch_draws,
        joint_round=True,
        adjoint_path="strips" if sparse else "wide_bank",
        **tiles,
    )
    initial = replace(
        prior,
        gate_stripe=True,
        gate_staged=True,
        gate_path=gate_path,
        joint_peaks=joint_peaks,
        linear_pack=True,
        adjoint_path=paths[0],
        down_dw_tile=down[0],
        gu_dw_tile=gu[0],
        dx_k128=bool(gu[0]),
    )
    if short:
        initial = replace(initial, pack_scales=True, joint_dy=True)
    old = SiTUSchedule(
        batch_draws=batch_draws,
        joint_round=True,
        adjoint_path=prior.adjoint_path,
        dy_tile="32x4",
        z_tile="8x4",
        gu_tile="8x4",
        down_tile="8x4",
        x_tile="8x4",
    )
    compact = replace(initial, **{k: "16x16" for k in tiles})
    packed = replace(initial, pack_scales=True)
    long = replace(initial, dy_tile="32x16", x_tile="32x16", pack_scales=True)
    seeds = {
        "previous": old,
        "full_tiles": prior,
        "packed": packed,
        "compact": compact,
        "long": long,
        "initial": initial,
    }
    # Underfilled weight-gradient grids can benefit from four K128 stages
    # instead of two K256 stages. Try switching dX and dW together, then
    # expose each independently. K128 is already mandatory for odd K/128.
    underfilled = min(2 * h * k, o * h) // 16384 < sm_count
    axes = {"bundle": tuple(seeds)}
    if joint_peaks:
        axes["joint_peaks"] = (True, False)
    axes["gate_path"] = (
        ("tma", "standard", "pingpong") if alternate else ("tma", "standard")
    )
    if len(down) > 1:
        axes["down_dw_tile"] = down
    if len(gu) > 1:
        axes["gu_dw_tile"] = gu
    axes["gate_stripe"] = (True, False)
    axes["gate_staged"] = (True, False)
    axes["linear_pack"] = (True, False)
    if h % 256 == 0:
        axes["down_k128"] = (False, True)
    if underfilled and m % 256 == 0:
        axes["backward_k128"] = (True, False)
    axes["adjoint_path"] = paths
    if m % 256 == 0:
        axes["dw_k128"] = (True, False)
    axes.update(
        {
            "dx_k128": (True, False),
            "pack_scales": (True, False),
            **{
                key: tuple(
                    dict.fromkeys(
                        (
                            value,
                            "16x16",
                            "32x16",
                            "8x8",
                            "16x8",
                            "8x4",
                            "32x4",
                            "16x4",
                            "32x8",
                        )
                    )
                )
                for key, value in tiles.items()
            },
            "joint_round": (True, False),
            "xor_exchange": (False, True),
            "adjoint_warps": (16, 8),
            "gate_warps": (16, 8),
            "row_restore": (True, False),
            "keep_derivative": (True, False),
        }
    )

    if short:
        # Non-joint rounding uses 128-point transforms in the partner path.
        axes.pop("joint_round")
        axes["joint_dy"] = (True, False)
        axes["bundle"] = ("initial", "compact", "long")
        if joint_peaks:
            # The dY and partner packs share a layout. Let one mutation
            # select the complete schedule from an incompatible parent.
            seeds["joined"] = replace(
                initial,
                adjoint_path="paired_join",
                z_tile="32x16",
                gu_tile="32x16",
                x_tile="32x16",
                down_tile="16x16",
            )
            seeds["wide"] = replace(seeds["joined"], adjoint_path="paired_wide")
            # Try both partner pairs in one mutation. The public default
            # and 128-point transform keep their original schedules.
            seeds["wide64"] = replace(
                seeds["wide"],
                joint_tile="64x32x128" if k <= 512 else "64x64x256",
                # Include the measured K128 down projection in the same
                # proposal so a short search reaches the complete plan.
                down_k128=m >= 4096 and k <= 768 and h >= 1024 and h % 256 == 0,
            )
            seeds["evict64"] = replace(seeds["wide64"], adjoint_path="paired_evict")
            seeds["one_grid"] = replace(seeds["evict64"], joint_pack="x4")
            axes["bundle"] += ("joined", "wide", "wide64", "evict64", "one_grid")
            axes["gate_path"] += ("pairs",)
            seeds["save_pairs"] = replace(
                seeds["one_grid"], gate_path="pairs", gate_warps=16
            )
            seeds["corrected"] = replace(
                seeds["save_pairs"], adjoint_path="paired_corrected"
            )
            axes["bundle"] += ("save_pairs", "corrected")
            axes["down_parallel"] = ("", "dw_first", "hidden_first")
            seeds["overlap"] = replace(seeds["corrected"], down_parallel="dw_first")
            axes["gu_parallel"] = ("", "dw_first", "dx_first")
            seeds["overlap_both"] = replace(
                seeds["overlap"], gu_parallel="dw_first", gu_dw_tile="", dw_k128=True
            )
            axes["bundle"] += ("overlap", "overlap_both")
            axes["joint_pack"] = ("", *_PACK_GRIDS)
            axes["joint_tile"] = ("", *_JOINT_TILES)
            axes["adjoint_path"] += (
                "paired_join",
                "paired_wide",
                "paired_evict",
                "paired_corrected",
            )
            if m >= 8192 and m % 256 == 0:
                axes["adjoint_path"] += ("paired_half",)
                seeds["half_grid"] = replace(
                    seeds["one_grid"], adjoint_path="paired_half"
                )
                axes["bundle"] += ("half_grid",)
            if k == o and _hidden_panel_rows(m, h, o, 1):
                # Starting here also lets a short search measure this schedule
                # before independently mutating the joined partner layouts.
                initial = replace(seeds["wide64"], adjoint_path="paired_panel")
                axes["adjoint_path"] += ("paired_panel",)
                seeds["panel"] = initial
                axes["bundle"] += ("panel",)

    if allow_split_k:
        # Prefer a single wave of independent reductions. Each axis can
        # still choose its own full tile or an unsplit, smaller tile.
        for key, elements in (("down_dw_tile", o * h), ("gu_dw_tile", 2 * h * k)):
            split = tuple(
                name
                for name, (_, parts) in _SPLIT_DW.items()
                if m % (128 * parts) == 0 and elements * parts < 2**31
            )
            if split:
                axes[key] = tuple(
                    dict.fromkeys((*axes.get(key, ("",)), "64x64", "64x128", *split))
                )
        if (
            short
            and joint_peaks
            and k == o
            and k in (512, 768)
            and h == 512
            and m in (8192, 16384, 32768)
        ):
            down_tile, gu_tile = (
                (
                    ("64x128_split4", "64x128_split2")
                    if k == 512
                    else ("64x128_split2", "64x128")
                )
                if m == 8192
                else (
                    ("128x128_split8", "128x128_split4")
                    if k == 512
                    else ("128x128_split4", "128x128_split2")
                )
            )
            # Pair the split proposal with an identical unsplit control.
            control = replace(
                seeds["wide64"],
                joint_tile="64x64x256",
                down_dw_tile="64x64",
                gu_dw_tile="64x64",
                dx_k128=False,
                **{key: "16x16" for key in tiles},
            )
            seeds["small_dw"] = control
            seeds["split_dw"] = replace(
                control, down_dw_tile=down_tile, gu_dw_tile=gu_tile
            )
            axes["bundle"] = ("small_dw", "split_dw", *axes["bundle"])
            initial = seeds["split_dw"]

    def update(plan, key, value):
        if key == "bundle":
            return seeds[value]
        if key == "joint_pack" and value:
            return replace(
                plan,
                gate_stripe=True,
                gate_staged=True,
                gate_path="tma" if plan.gate_path == "standard" else plan.gate_path,
                joint_peaks=True,
                linear_pack=True,
                joint_pack=value,
            )
        if plan.joint_pack and (
            (key == "gate_path" and value == "standard")
            or (
                key in ("gate_stripe", "gate_staged", "joint_peaks", "linear_pack")
                and not value
            )
        ):
            plan = replace(plan, joint_pack="")
        if key in ("down_parallel", "gu_parallel"):
            if value and plan.adjoint_path not in _JOINED:
                plan = update(plan, "adjoint_path", "paired_corrected")
            return replace(plan, **{key: value})
        if key == "joint_tile":
            if value and plan.adjoint_path not in _JOINED:
                plan = update(plan, "adjoint_path", "paired_wide")
            return replace(plan, joint_tile=value)
        if key == "adjoint_path" and value in _JOINED:
            return replace(
                plan,
                adjoint_path=value,
                gate_path="tma" if plan.gate_path == "standard" else plan.gate_path,
                gate_stripe=True,
                gate_staged=True,
                row_restore=True,
                joint_dy=True,
                joint_peaks=True,
                pack_scales=True,
                keep_derivative=True,
                xor_exchange=False,
                adjoint_warps=16,
            )
        if key == "adjoint_path" and (
            plan.joint_tile or plan.down_parallel or plan.gu_parallel
        ):
            plan = replace(plan, joint_tile="", down_parallel="", gu_parallel="")
        if plan.adjoint_path in _JOINED and (
            (key == "gate_path" and value == "standard")
            or (
                key
                in (
                    "joint_dy",
                    "joint_peaks",
                    "pack_scales",
                    "row_restore",
                    "gate_stripe",
                    "gate_staged",
                )
                and not value
            )
        ):
            plan = replace(
                plan,
                adjoint_path="paired",
                joint_tile="",
                down_parallel="",
                gu_parallel="",
            )
        if key == "dy_tile" and plan.joint_dy:
            return plan
        if key == "gate_path" and value == "pairs":
            return replace(
                plan, gate_path=value, gate_warps=16, gate_stripe=True, gate_staged=True
            )
        if key == "gate_warps" and plan.gate_path == "pairs" and value != 16:
            return replace(plan, gate_path="tma", gate_warps=value)
        if key == "gate_path" and value != "standard":
            return replace(plan, gate_path=value, gate_stripe=True, gate_staged=True)
        if key == "gate_warps" and plan.gate_path == "pingpong":
            return plan
        if key == "gate_stripe" and not value:
            return replace(
                plan, gate_stripe=False, gate_staged=False, gate_path="standard"
            )
        if key == "gate_staged" and not value:
            return replace(plan, gate_staged=False, gate_path="standard")
        if key == "gate_staged" and value:
            return replace(plan, gate_stripe=True, gate_staged=True)
        if key == "backward_k128":
            return replace(
                plan,
                dw_k128=value and not (plan.down_dw_tile and plan.gu_dw_tile),
                dx_k128=value and plan.row_restore,
            )
        if key == "dw_k128" and plan.down_dw_tile and plan.gu_dw_tile:
            return plan
        if key == "dx_k128" and not plan.row_restore:
            return plan
        if key == "row_restore" and not value:
            plan = replace(plan, dx_k128=False)
        if key == "joint_round" and not value:
            return replace(plan, joint_round=False, pack_scales=False)
        if key == "pack_scales" and not plan.joint_round:
            return plan
        plan = replace(plan, **{key: value})
        if plan.down_dw_tile and plan.gu_dw_tile:
            plan = replace(plan, dw_k128=False)
        if plan.adjoint_path in (
            "strips",
            "strips_wide",
            "paired",
            *_JOINED,
        ):
            return replace(
                plan,
                xor_exchange=False,
                keep_derivative=True,
                adjoint_warps=16 if plan.row_restore else plan.adjoint_warps,
            )
        if plan.adjoint_path in ("wide_bank", "wide_refine"):
            return replace(plan, xor_exchange=False)
        return plan

    return initial, axes, update


def tune_situ_eden(
    x,
    gu,
    down,
    *,
    output_dir="autotune_results/situ_eden",
    alpha=0.5,
    batch_draws=False,
    rotation_size=128,
    max_trials=8,
    time_budget_s=90.0,
    seed=0,
    reuse_cached=False,
    allow_split_k=False,
    progress=None,
):
    """Tune full training graphs before compile. Return a persistent RTX result.

    Pass the same rotation_size to situ_eden when applying the result.
    Set allow_split_k=True to include FP32 partial reductions for weight
    gradients. Different accumulation order can change BF16 rounding.
    Set reuse_cached to keep the measured winner even if a previous run
    stopped before max_trials. By default, resume the previous search.
    RHT16 requires batch_draws=True. Forward scaling is always 1x16. Correctness uses identical RNG draws for
    every candidate and no model parameters, gradients or RNG are mutated.
    """
    if torch.compiler.is_compiling() or x.device.type != "cuda":
        raise ValueError("Tune on a CUDA device outside compilation and capture")
    with torch.cuda.device(x.device), torch.enable_grad():
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Tune before graph capture")
        _arguments(x, gu, down, alpha, 16, False, None)
        stream = torch.cuda.Stream(device=x.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.random.fork_rng(devices=[x.device]):
            torch.cuda.manual_seed(711)
            args = tuple(t.detach().requires_grad_() for t in (x, gu, down))
            dy = state = expected = None
            initial, axes, update = _search_space(
                x.numel() // x.shape[-1],
                x.shape[-1],
                down.shape[1],
                down.shape[0],
                torch.cuda.get_device_properties(x.device).multi_processor_count,
                batch_draws,
                alpha,
                rotation_size,
                allow_split_k=allow_split_k,
            )

            def run(plan):
                y = situ_eden(
                    *args,
                    square=False,
                    schedule=plan,
                    alpha=alpha,
                    rotation_size=rotation_size,
                )
                return (y.detach(), *torch.autograd.grad(y, args, dy))

            def evaluate(plan):
                # Defer compilation of the oracle until there is a fresh trial.
                nonlocal expected, dy, state
                if expected is None:
                    dy = torch.randn(
                        (*x.shape[:-1], down.shape[0]), device=x.device, dtype=x.dtype
                    )
                    state = torch.cuda.get_rng_state(x.device)
                    expected = run(
                        SiTUSchedule(
                            batch_draws=batch_draws,
                            joint_round=rotation_size == 16,
                            keep_derivative=False,
                            row_restore=False,
                            transpose_cols=32,
                            dy_cols=32,
                        )
                    )
                    stream.synchronize()
                start = time.monotonic()
                stage = "compile_error"
                try:
                    torch.cuda.set_rng_state(state, x.device)
                    got = run(plan)
                    stage = "runtime_error"
                    errs = [
                        float(
                            (a.float() - b.float()).norm()
                            / b.float().norm().clamp_min(1e-20)
                        )
                        for a, b in zip(got, expected, strict=True)
                    ]
                    if not all(e <= 0.005 for e in errs):
                        return TrialOutcome(
                            "correctness_error", error=f"relative L2 {errs}"
                        )
                    graph = torch.cuda.CUDAGraph()
                    with capture_graph(graph, stream):
                        outputs = run(plan)
                    compile_ms = 1000 * (time.monotonic() - start)
                    _warm_measurement_graph(graph)
                    times, metadata = measure_graph_batches(
                        graph, samples=7, calls_per_sample=3, device=x.device
                    )
                    if not all(torch.isfinite(t).all() for t in outputs):
                        return TrialOutcome(
                            "correctness_error", error="Nonfinite replay"
                        )
                    return TrialOutcome(
                        "ok",
                        median_ms=median(times),
                        timings_ms=times,
                        compile_ms=compile_ms,
                        metadata={**metadata, "relative_l2": errs},
                    )
                except Exception as exc:  # noqa: BLE001 - record failed CuTe trials after checking device health
                    raise_if_fatal_device_context_error(exc)
                    return TrialOutcome(stage, error=str(exc))

            revision = 22 if "joint_pack" in axes else 14 if rotation_size == 16 else 10
            ctx = KernelContext(
                "dense_situ_eden",
                revision,
                {
                    **({"allow_split_k": True} if allow_split_k else {}),
                    **({"rotation_size": 16} if rotation_size == 16 else {}),
                    "shape": [
                        x.numel() // x.shape[-1],
                        x.shape[-1],
                        down.shape[1],
                        down.shape[0],
                    ],
                    "alpha": float(alpha),
                    "batch_draws": batch_draws,
                    "scaling": "current_row_46",
                    "phase": "training",
                    "execution": "eager_graph",
                },
                device=DeviceFingerprint.current(x.device).as_dict(),
            )

            def reject(plan):
                for key in ("down_parallel", "gu_parallel"):
                    if getattr(plan, key) and getattr(plan, key) not in axes.get(
                        key, ()
                    ):
                        return (
                            "implementation_rejected",
                            "Incompatible SiTU product overlap",
                        )
                if plan.joint_pack and plan.joint_pack not in axes.get(
                    "joint_pack", ()
                ):
                    return "implementation_rejected", "Incompatible SiTU pack grid"
                for key in ("down_dw_tile", "gu_dw_tile"):
                    tile = getattr(plan, key)
                    if tile in _SPLIT_DW and tile not in axes.get(key, ()):
                        return (
                            "implementation_rejected",
                            "Incompatible split-K schedule",
                        )
                if plan.batch_draws != batch_draws:
                    return "implementation_rejected", "Incompatible random draws"
                if rotation_size == 16 and not plan.joint_round:
                    return "implementation_rejected", "RHT16 requires joint rounding"
                if rotation_size != 16 and (
                    plan.adjoint_path == "paired" or plan.joint_dy
                ):
                    return "implementation_rejected", "Paired derivative requires RHT16"
                return None

            adapter = DiscreteKernelAdapter(
                context=ctx,
                initial_config=initial,
                axes=axes,
                config_id_fn=lambda c: stable_id(asdict(c)),
                serialize_fn=asdict,
                deserialize_fn=lambda c: SiTUSchedule(**c),
                update_fn=update,
                evaluator=evaluate,
                rejection_fn=reject,
            )
            store = JsonlTuningStore(output_dir)
            if reuse_cached:
                cached = cached_first_hit(adapter, store, progress=progress)
                if cached is not None:
                    return cached
            policy = HybridTuningPolicy(
                portfolio="random_local",
                cost_model_trials=1,
                max_trials=max_trials,
                time_budget_s=time_budget_s,
                seed=seed,
                transfer_history=False,
                confirmation_repeats=1,
                confirmation_ratio=0.02,
            )
            result = make_hybrid_autotuner(
                adapter, store, policy, progress=progress
            ).tune()
            stream.synchronize()
            return result
