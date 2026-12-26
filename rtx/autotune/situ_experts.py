"""Bounded pre-capture training search for grouped SiTU-EDEN."""

import time
from dataclasses import asdict, replace
from statistics import median

import torch

from ..experimental_situ_eden import _hidden_panel_rows
from ..experimental_situ_moe import (
    _JOINT_BANKS,
    _PARALLEL_BANKS,
    _REUSE_TILES,
    SiTUExpertSchedule,
    _check_square_weights,
    _dx_panels,
    situ_eden_routed_experts,
)
from .core import DiscreteKernelAdapter, KernelContext, stable_id
from .first_hit import FirstHitPolicy, tune_first_hit
from .legacy import DeviceFingerprint
from .measurement import capture_graph, measure_graph_batches
from .outcomes import TrialOutcome, raise_if_fatal_device_context_error
from .preparation_runtime import _warm_measurement_graph
from .store import JsonlTuningStore


def _serialize(plan):
    # Preserve stored IDs outside the dynamic square search.
    data = asdict(plan)
    if not plan.wide_down:
        del data["wide_down"]
    if not plan.joint_scatter:
        del data["joint_scatter"]
    if not plan.half_panel:
        del data["half_panel"]
    return data


def _contrast_down_panels(capacity, packed_x_bytes, down_panels):
    # Large expansions can push even a half-width BF16 panel beyond L2.
    return (
        capacity >= 1024
        and packed_x_bytes >= 48 * 2**20
        and 128 in down_panels
        and max(down_panels) > 128
    )


def _prep_neighbors(parent):
    """Keep all GEMMs, gradient tiles and panel widths fixed for each comparison."""
    joined = replace(parent, weights_first=True, joint_scatter=True)
    if not (parent.grouped_scales and parent.scatter_input):
        raise ValueError("Preparation search requires grouped input scatter")
    return tuple(
        dict.fromkeys(
            (
                parent,
                *(replace(joined, overlap_scan=s) for s in _JOINT_BANKS),
                *(replace(joined, overlap_scan=s) for s in _PARALLEL_BANKS),
                *(
                    replace(joined, overlap_scan=s)
                    for s in ("gate_stream", "gate_cta", "down_cta", "down_stream")
                ),
                replace(joined, overlap_scan="", joint_scatter=False),
            )
        )
    )


def _space(
    c,
    h,
    route_gradient="output",
    *,
    panels=(0,),
    down_panels=(0,),
    packed_x_bytes=0,
    expanded_rows=0,
    channels=0,
    routes=0,
    weight_bytes=0,
    rotation_size=128,
    square_weights=False,
    scatter_eligible=False,
    fixed_weight_scale=False,
):
    _check_square_weights(square_weights, h, rotation_size)
    if square_weights and route_gradient != "hidden":
        raise ValueError("Square weights require hidden route gradients")
    # Count both E2M1 and E4M3 bytes. Small partners already fit comfortably
    # in cache on the measured shapes. Keep their trial budget for tiling.
    reverse = route_gradient == "hidden" and packed_x_bytes >= 48 * 2**20
    base = SiTUExpertSchedule(dx_panel=panels[0], reverse_x=reverse)
    axes = {
        "adjoint": ("wide_refine", "strips", "wide_bank", "alternating"),
        "gate": ("tma", "pingpong"),
        "pack_scales": (True, False),
        "dx_k128": (False, True),
    }
    if route_gradient == "hidden":
        axes["adjoint"] = ("wide_refine", "strips", "strips_wide", "wide_route")
        base = replace(base, adjoint="strips_wide" if h == 128 else "wide_route")
    if ((c + 127) // 128) % 2 == 0:
        axes["dw_k128"] = (False, True)
    if h % 256 == 0:
        axes["down_k128"] = (False, True)
    compact = h == 128 and route_gradient == "hidden"
    paired = compact and rotation_size == 16
    if paired:
        axes["adjoint"] += ("paired", "paired_wide")
    if compact:
        axes["down_peaks"] = (True, False)
        axes["packed_gather"] = (True, False)
        base = replace(
            base,
            adjoint="wide_route" if c <= 512 else "strips_wide",
            dw_k128="dw_k128" in axes,
            dx_k128=True,
            down_peaks=True,
            packed_gather=c > 512,
        )
    fields = ("dy_tile", "z_tile", "x_tile", "gu_tile", "down_tile")
    for field in fields:
        axes[field] = ("16x16", "32x16", "8x8", "16x8")
    # Two token groups fit a CTA with RHT16. Try a single derivative
    # pass first on longer segments and larger routed matrices. Keep the
    # fused projection ahead on small segments to avoid writing dHidden.
    if paired and (c > 512 or packed_x_bytes >= 16 * 2**20):
        base = replace(base, adjoint="paired", packed_gather=True)
    seeds = [base]
    if paired:
        axes["partner_fusion"] = ("none", "down", "gate_up", "both")
        # The gate/up pair keeps both packed operands live at once. Try
        # only the down pair first when the routed input is large.
        separate = base
        base = replace(base, partner_fusion="down")
        if packed_x_bytes < 24 * 2**20:
            base = replace(
                base,
                partner_fusion="both",
                z_tile="32x16",
                down_tile="32x16",
                gu_tile="32x16",
            )
        seeds = [base, separate]
    if len(panels) > 1:
        axes["dx_panel"] = panels
        seeds.extend(replace(base, dx_panel=p) for p in panels[1:3])
    if reverse:
        axes["reverse_x"] = (True, False)
        seeds.append(replace(base, reverse_x=False))
    if compact:
        # The native packed gather belongs to the split epilogue. Compare
        # the two complete paths and retain the pre-fusion control.
        split = replace(base, adjoint="strips_wide", packed_gather=True)
        if paired:
            seeds.append(replace(split, adjoint="paired"))
        seeds.extend(
            [
                split,
                replace(base, adjoint="wide_route", packed_gather=False),
                replace(split, down_peaks=False, packed_gather=False),
                replace(split, packed_gather=False),
                replace(split, dx_k128=False, dw_k128=False),
            ]
        )
    if route_gradient == "hidden":
        seeds.append(replace(base, adjoint="wide_refine", packed_gather=False))
        if h == 128:
            seeds.append(replace(base, adjoint="strips"))
    for changes in (
        {},
        {k: True for k in axes if k.endswith("_k128")},
        dict.fromkeys(fields, "16x16"),
        {"gate": "pingpong"},
        dict.fromkeys(fields, "32x16"),
        {"pack_scales": False},
    ):
        for mode in (
            base.adjoint,
            "wide_refine" if h == 128 and route_gradient == "hidden" else "strips",
        ):
            seeds.append(replace(base, adjoint=mode, **changes))
    for name, values in axes.items():
        for value in values:
            seeds.append(replace(base, **{name: value}))
    if compact:
        seeds = [
            replace(p, packed_gather=False)
            if p.adjoint not in ("strips", "strips_wide", "paired", "paired_wide")
            else p
            for p in seeds
        ]
    if paired:
        seeds = [
            p if p.pack_scales else replace(p, partner_fusion="none") for p in seeds
        ]
    if square_weights:
        # The transposed weights are already packed. Only Z, X and dY
        # still have independent transpose shapes to tune.
        for key in ("gu_tile", "down_tile", "partner_fusion", "pack_scales"):
            axes.pop(key)
        seeds = [
            replace(
                p,
                gu_tile="16x16",
                down_tile="16x16",
                partner_fusion="none",
                pack_scales=True,
            )
            for p in seeds
        ]
        if scatter_eligible:
            # Give direct scatter and the existing gather the same opening
            # schedule. Reserve other early slots for independent tile changes.
            axes["scatter_input"] = (False, True)
            scatter = [replace(p, scatter_input=True) for p in seeds]
            seeds = [seeds[0], *scatter, *seeds[1:]]
        if len(down_panels) > 1:
            # Start with a cache-sized panel on large expansions. Pair with
            # the original full projection before spending trials on tiling.
            axes["down_panel"] = down_panels
            first = down_panels[0]
            seeds = [replace(p, down_panel=first) for p in seeds]
            i = int(scatter_eligible)
            seeds[i + 1 : i + 1] = [
                replace(seeds[i], down_panel=width) for width in down_panels[1:]
            ]
        if scatter_eligible:
            axes["weights_first"] = (False, True)
            # Pair with the same panel and adjoint before exploring new tiles.
            early = [replace(p, weights_first=True) for p in seeds if p.scatter_input]
            seeds.insert(1 + len(down_panels), early[0])
            seeds.extend(early[1:])
            # Try grouped scales alongside gather early. Keep the original
            # scatter for a direct comparison and never offer it to padded pools.
            axes["grouped_scales"] = (False, True)
            matched = [
                replace(p, grouped_scales=True) for p in seeds if p.scatter_input
            ]
            seeds.insert(2 + len(down_panels), seeds[1])
            seeds[1] = matched[0]
            seeds.extend(matched[1:])
        # Leave the matched panel and scatter comparisons together. Spend
        # one early trial on both smaller slot tiles, then isolate each axis.
        short, wide = _REUSE_TILES
        for name in ("x_tile", "z_tile"):
            axes[name] += (short, wide)
        parent = seeds[int(scatter_eligible)]
        position = len(down_panels) + 2 * int(scatter_eligible)
        seeds.insert(
            position, replace(parent, x_tile=short if c <= 512 else wide, z_tile=short)
        )
        # At 8 MiB of expanded FP4 input the equivalent BF16 output
        # already occupies ~28 MiB. Try the channel panel with the
        # transpose and derivative together while retaining the controls.
        panel = max(down_panels) if packed_x_bytes >= 8 * 2**20 else parent.down_panel
        seeds.insert(
            position + 1,
            replace(
                parent,
                adjoint="paired_wide",
                packed_gather=True,
                weights_first=scatter_eligible and c < 512,
                down_panel=panel,
                x_tile=wide if packed_x_bytes >= 8 * 2**20 else short,
                z_tile=wide if packed_x_bytes >= 16 * 2**20 else short,
            ),
        )
        # Expose the smaller token-axis transpose both independently and
        # with early payload scatter. Only full permutations can scatter.
        axes["dy_tile"] += (wide,)
        token = replace(seeds[position + 1], dy_tile=wide)
        proposals = [token]
        if scatter_eligible:
            axes["scatter_dy"] = (False, True)
            proposals.insert(0, replace(token, scatter_dy=True))
            seeds.append(replace(seeds[position + 1], scatter_dy=True))
        # The register gate saves the CTA exchange but costs shuffles.
        # Pair it with the same transpose and scatter on short expert pools.
        axes["gate"] += ("register",)
        register = replace(proposals[0], gate="register")
        if c <= 512:
            proposals.insert(1, register)
        else:
            seeds.append(register)
        seeds[position + 1 : position + 1] = proposals
        if scatter_eligible:
            # Cross the bank order with the measured derivative and token
            # tiles. Keep the original early-pack control for longer runs.
            axes["overlap_scan"] = ("", "gate", "down")
            first, second = ("down", "gate") if c < 512 else ("gate", "down")
            early_index = 1 + len(down_panels)
            early_control = seeds[early_index]
            candidate = replace(proposals[0], weights_first=True, overlap_scan=first)
            seeds[early_index] = candidate
            seeds[position + 1 + len(proposals) : position + 1 + len(proposals)] = [
                replace(candidate, overlap_scan=second),
                replace(candidate, overlap_scan=""),
                early_control,
            ]
            seeds.extend(
                replace(register, weights_first=True, overlap_scan=order)
                for order in (first, second)
            )
            if not fixed_weight_scale:
                axes["overlap_scan"] += (
                    "gate_cta",
                    "down_cta",
                    "gate_stream",
                    "down_stream",
                )
                # Preserve the ordinary scan for small pools. For larger
                # capacities try both before branching out to gate layouts.
                block = replace(candidate, overlap_scan=first + "_cta")
                stream = replace(candidate, overlap_scan=first + "_stream")
                # One full H128 gate/up and down refresh can fill most
                # of the L2 on a 5090. Compare the same two grids with
                # and without early eviction before changing tile geometry.
                if weight_bytes >= 64 * 2**20:
                    seeds[early_index + 1 : early_index + 1] = [stream, block]
                elif c >= 1024:
                    seeds.insert(early_index + 1, block)
                else:
                    seeds.append(block)
                axes["joint_scatter"] = (False, True)
                axes["adjoint"] += ("paired_fma", "paired_stream")
                target = stream if weight_bytes >= 48 * 2**20 else block
                joined = replace(target, joint_scatter=True)
                if panel:
                    # The down GEMM consumes a single K tile at H128. Pair
                    # independent stores with a corrected SiTU epilogue, then
                    # expose each axis on the identical bank order and panels.
                    axes["gate"] += ("fma",)
                    axes["wide_down"] = (False, True)
                    pair = replace(target, gate="fma", wide_down=True)
                    joint_pair = replace(pair, joint_scatter=True)
                    if c >= 512 and packed_x_bytes >= 16 * 2**20:
                        # Keep the unhinted controls and the last-use variant
                        # together. Defer the smallest redundant panel if the
                        # opening would otherwise exceed eight trials.
                        if early_index >= 5:
                            seeds.insert(8, seeds.pop(early_index - 1))
                        start = min(early_index + 2, 5)
                        streamed = replace(joint_pair, adjoint="paired_stream")
                        if _contrast_down_panels(c, packed_x_bytes, down_panels):
                            # Contrast both panel widths and both dY orders
                            # on the same fused plan within eight trials.
                            stripe = "64x64x128_stripe64"
                            axes["dy_tile"] += (stripe,)
                            narrow = replace(streamed, down_panel=128)
                            seeds[start:start] = [
                                streamed,
                                narrow,
                                replace(narrow, dy_tile=stripe),
                                joint_pair,
                                pair,
                            ]
                        else:
                            seeds[start:start] = [pair, joint_pair, streamed]
                    else:
                        seeds.extend((pair, joint_pair))
                    seeds.extend(
                        (replace(target, gate="fma"), replace(target, wide_down=True))
                    )
                if c >= 512 and (not panel or packed_x_bytes < 16 * 2**20):
                    short_pool = [joined]
                    if c == 512:
                        short_pool.append(replace(joined, gate="register"))
                        if panel:
                            # Keep a matching wide transpose with input-first
                            # packing before trying three joint variants.
                            for i, old in enumerate(seeds[:early_index]):
                                if old.scatter_input and old.down_panel == panel:
                                    seeds.append(old)
                                    seeds[i] = proposals[0]
                                    break
                    if panel and 0 in down_panels:
                        short_pool.append(replace(joined, down_panel=0))
                    # Match the existing unpanelled grid, including its gate.
                    # Keep both schedules in the first eight small-pool trials.
                    corrected = replace(short_pool[-1], adjoint="paired_fma")
                    hinted = replace(corrected, adjoint="paired_stream")
                    if (c, expanded_rows, channels, routes) == (512, 16384, 512, 4):
                        axes["overlap_scan"] += ("compact_cta",)
                        short_pool.append(
                            replace(corrected, overlap_scan="compact_cta")
                        )
                    if weight_bytes < 48 * 2**20:
                        short_pool.append(corrected)
                        if c >= 1024 and packed_x_bytes >= 8 * 2**20:
                            short_pool.append(hinted)
                            if (c, expanded_rows, channels, routes) == (
                                1024,
                                32768,
                                512,
                                4,
                            ):
                                axes["dy_tile"] += ("64x64x128_parallel",)
                                short_pool.append(
                                    replace(hinted, dy_tile="64x64x128_parallel")
                                )
                        else:
                            seeds.append(hinted)
                    else:
                        seeds.extend((corrected, hinted))
                    start = min(early_index + 2, 8 - len(short_pool))
                    seeds[start:start] = short_pool
                else:
                    seeds.append(joined)
                    seeds.append(replace(joined, adjoint="paired_fma"))
                seeds.append(replace(block, overlap_scan=second + "_cta"))
                seeds.extend((stream, replace(stream, overlap_scan=second + "_stream")))
        for tile in (short, wide):
            seeds.extend(
                (
                    replace(parent, x_tile=tile),
                    replace(parent, z_tile=tile),
                    replace(parent, x_tile=tile, z_tile=tile),
                )
            )
    elif h == 256 and route_gradient == "hidden" and rotation_size == 16:
        # Row weights retain their backward layout. Compare the full
        # projection with a reusable output panel and both gate schedules.
        opening = []
        if len(down_panels) > 1:
            axes["down_panel"] = down_panels
        if scatter_eligible:
            for key in ("scatter_input", "weights_first", "grouped_scales"):
                axes[key] = (False, True)
        if scatter_eligible or len(down_panels) > 1:
            fast = replace(
                base,
                scatter_input=scatter_eligible,
                weights_first=scatter_eligible,
                grouped_scales=scatter_eligible,
            )
            for width in down_panels:
                if width:
                    opening.extend(
                        replace(fast, down_panel=width, gate=gate)
                        for gate in axes["gate"]
                    )
            seeds = [base, *opening, fast, *seeds[1:]]
            if scatter_eligible:
                seeds += [
                    replace(fast, weights_first=False),
                    replace(fast, grouped_scales=False),
                ]
            if opening:
                seeds += [
                    replace(
                        p,
                        down_panel=down_panels[0],
                        scatter_input=scatter_eligible,
                        weights_first=scatter_eligible,
                        grouped_scales=scatter_eligible,
                    )
                    for p in seeds
                    if not p.down_panel
                ]
    # A 128-channel BF16 panel plus operands can exceed L2. Keep the
    # original panel and a narrower scratch candidate in the quick search.
    if (
        expanded_rows * 128 * 2 >= 64 * 2**20
        and "64x64x128_stripe64" in axes["dy_tile"]
    ):
        parent = next(
            p
            for p in seeds
            if p.dy_tile == "64x64x128_stripe64" and p.down_panel == 128
        )
        axes["half_panel"] = (False, True)
        matched = replace(parent, dx_panel=128)
        split = replace(matched, half_panel=True, wide_down=False, dx_k128=False)
        seeds[2:2] = [matched, split, replace(matched, dy_tile="64x64x256")]
        seeds.extend((replace(split, wide_down=True), replace(split, dx_k128=True)))
    if "64x64x128_stripe64" in axes["dy_tile"] and _hidden_panel_rows(
        expanded_rows, h, channels, expanded_rows // c
    ):
        # Keep both dY orders and compare the FP32 scratch change against
        # the same BF16 scratch width. Do not enlarge the trial budget.
        axes["adjoint"] += ("paired_panel",)
        parent = next(
            p
            for p in seeds
            if p.adjoint == "paired_stream"
            and p.dy_tile == "64x64x128_stripe64"
            and p.down_panel == 128
            and p.half_panel == ("half_panel" in axes)
        )
        plain = replace(parent, half_panel=False, wide_down=True, dx_k128=True)
        unstriped = replace(plain, dy_tile="64x64x256")
        opening = [
            parent,
            replace(parent, adjoint="paired_panel"),
            plain,
            unstriped,
            replace(unstriped, down_panel=max(down_panels)),
        ]
        if not parent.half_panel:
            # At 32K the unstriped token gather also competes with stripes.
            opening.append(replace(unstriped, adjoint="paired_panel"))
        seeds[2:2] = opening
    plans = list(dict.fromkeys(seeds))
    if (
        "joint_scatter" in axes
        and expanded_rows
        and channels
        and routes
        and expanded_rows % c == 0
        and (expanded_rows // c * channels) % 256 == 0
    ):
        axes["overlap_scan"] += _JOINT_BANKS + _PARALLEL_BANKS
        # Preserve the eight opening trials. Compare the same GEMMs under
        # different bank schedules before expanding the longer search.
        # Reuse the opening compact or streaming control. The early
        # bank-only schedules may not yet include the scatter launch.
        parents = [p for p in plans[:8] if p.grouped_scales and p.overlap_scan]
        if not parents:
            parents = [p for p in plans if p.joint_scatter]
        parent = min(
            parents,
            key=lambda p: (
                p.overlap_scan != "compact_cta",
                p.adjoint != "paired_stream",
                not p.overlap_scan.endswith("_stream"),
                not p.joint_scatter,
            ),
        )
        plans[8:8] = _prep_neighbors(parent)
        for gate in axes["gate"]:
            if gate != parent.gate:
                plans.extend(_prep_neighbors(replace(parent, gate=gate)))
    return axes, tuple(dict.fromkeys(plans))


def tune_situ_experts(
    x,
    gu,
    down,
    route,
    *,
    pools=0,
    route_gradient="output",
    rotation_size=128,
    square_weights=False,
    fixed_weight_scale=False,
    output_dir="autotune_results/situ_experts",
    max_trials=8,
    time_budget_s=90,
    progress=None,
    refine=False,
    preparation_base=None,
):
    """Tune the complete routed step with fixed assignments and stochastic policy.

    With preparation_base, compare only forward operand preparation schedules
    on an existing grouped-scatter plan. Keep a separate journal context.
    """
    if torch.compiler.is_compiling() or not x.is_cuda:
        raise ValueError("Tune on CUDA before compilation")
    if type(fixed_weight_scale) is not bool or (
        fixed_weight_scale and not square_weights
    ):
        raise ValueError("Fixed weight factors require square weights")
    ids, weights, inverse = route[:3]
    rows = ids.shape[0] * ((ids.shape[1] + 127) // 128 * 128)
    panels = _dx_panels(rows, x.shape[1], inverse.shape[1])
    down_panels = (0,)
    row_panels = (
        down.size(2) == 256 and route_gradient == "hidden" and rotation_size == 16
    )
    if (square_weights or row_panels) and inverse.shape[1] <= 32:
        if panels != (0,):
            down_panels = panels
        elif rows * x.shape[1] * 2 >= 32 * 2**20 and x.shape[1] % 256 == 0:
            down_panels = (0, x.shape[1] // 2)
    if row_panels and down_panels[0] > 256 and 256 in down_panels:
        down_panels = (256, *(p for p in down_panels if p != 256))
    scatter_eligible = (
        (square_weights or row_panels)
        and len(route) == 3
        and ids.numel() == inverse.numel() == rows
        and x.shape[0] % 128 == 0
        and x.shape[1] % 256 == 0
        and inverse.shape[1] <= 8
    )
    axes, plans = _space(
        ids.size(1),
        down.size(2),
        route_gradient,
        panels=panels,
        down_panels=down_panels,
        packed_x_bytes=rows * x.shape[1] * 9 // 16,
        expanded_rows=rows,
        channels=x.shape[1],
        routes=inverse.shape[1],
        weight_bytes=gu.nbytes + down.nbytes,
        rotation_size=rotation_size,
        square_weights=square_weights,
        scatter_eligible=scatter_eligible,
        fixed_weight_scale=fixed_weight_scale,
    )
    reference_plan = plans[0]
    scope = {}
    if preparation_base is not None:
        if "local_cta" not in axes.get("overlap_scan", ()):
            raise ValueError("Expected dynamic square H128 with full balanced slots")
        plans = _prep_neighbors(preparation_base)
        for plan in plans:
            plan.plan(rotation_size=rotation_size, square_weights=True)
        scope = {"preparation_base": _serialize(preparation_base)}
        axes = {
            key: tuple(dict.fromkeys(getattr(p, key) for p in plans))
            for key in ("overlap_scan", "weights_first", "joint_scatter")
        }
    with torch.cuda.device(x.device), torch.enable_grad():
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Tune before graph capture")
        ctx = KernelContext(
            "situ_eden_experts",
            35
            if "local_cta" in axes.get("overlap_scan", ())
            else 33
            if "64x64x128_parallel" in axes["dy_tile"]
            else 32
            if "compact_cta" in axes.get("overlap_scan", ())
            else 31
            if "paired_panel" in axes["adjoint"] and "half_panel" not in axes
            else 30
            if "paired_panel" in axes["adjoint"]
            else 29
            if "half_panel" in axes
            else 28
            if "64x64x128_stripe64" in axes["dy_tile"]
            else 26
            if "joint_scatter" in axes
            else 22
            if square_weights and not fixed_weight_scale
            else 20
            if square_weights
            else 16
            if row_panels
            else 15
            if scatter_eligible
            else 14
            if route_gradient == "hidden"
            and rotation_size == 16
            and down.size(2) == 128
            else 11
            if route_gradient == "hidden" and rotation_size == 16
            else 8,
            {
                "shape": [*x.shape, *ids.shape, inverse.size(1), down.size(2)],
                "pools": pools,
                "variable_routes": len(route) == 4,
                "precision": "nvfp4_ms_eden",
                "route_gradient": route_gradient,
                "rotation_size": rotation_size,
                "scaling": "fixed_2m10_square_weights_46"
                if fixed_weight_scale
                else "current_square_weights_46"
                if square_weights
                else "current_row_46",
                "phase": "training",
                **scope,
                "execution": "eager_graph",
            },
            device=DeviceFingerprint.current(x.device).as_dict(),
        )
        stream = torch.cuda.Stream(device=x.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.random.fork_rng(devices=[x.device]):
            args = tuple(t.detach().requires_grad_() for t in (x, gu, down, weights))
            dy = state = ref = None

            def run(plan):
                y = situ_eden_routed_experts(
                    *args[:3],
                    (ids, args[3], inverse, *route[3:]),
                    schedule=plan,
                    route_gradient=route_gradient,
                    rotation_size=rotation_size,
                    square_weights=square_weights,
                    fixed_weight_scale=fixed_weight_scale,
                )
                return y.detach(), *torch.autograd.grad(y, args, dy)

            def evaluate(plan):
                nonlocal dy, state, ref
                if ref is None:
                    torch.cuda.manual_seed(711)
                    dy = torch.randn_like(x, dtype=torch.float32)
                    state = torch.cuda.get_rng_state(x.device)
                    ref = run(
                        replace(
                            reference_plan,
                            adjoint="wide_refine",
                            partner_fusion="none",
                            dx_panel=0,
                            down_panel=0,
                            wide_down=False,
                            joint_scatter=False,
                            overlap_scan="",
                            grouped_scales=False,
                            scatter_dy=False,
                            scatter_input=False,
                            weights_first=False,
                            reverse_x=False,
                            down_peaks=False,
                            packed_gather=False,
                        )
                    )
                start = time.monotonic()
                try:
                    torch.cuda.set_rng_state(state, x.device)
                    actual = run(plan)
                    errors = [
                        float(
                            (a.float() - b.float()).norm()
                            / b.float().norm().clamp_min(1e-20)
                        )
                        for a, b in zip(actual, ref, strict=True)
                    ]
                    if (
                        not all(e <= 0.005 for e in errors)
                        or not torch.equal(actual[0], ref[0])
                        or not torch.equal(actual[4], ref[4])
                    ):
                        return TrialOutcome(
                            "correctness_error", error=f"relative L2 {errors}"
                        )
                    graph = torch.cuda.CUDAGraph()
                    with capture_graph(graph, stream):
                        results = run(plan)
                    compile_ms = 1000 * (time.monotonic() - start)
                    _warm_measurement_graph(graph)
                    times, meta = measure_graph_batches(
                        graph, samples=7, calls_per_sample=3, device=x.device
                    )
                    if not all(torch.isfinite(t).all() for t in results):
                        return TrialOutcome(
                            "correctness_error", error="Nonfinite graph replay"
                        )
                    return TrialOutcome(
                        "ok",
                        median_ms=median(times),
                        timings_ms=times,
                        compile_ms=compile_ms,
                        metadata={**meta, "relative_l2": errors},
                    )
                except Exception as exc:  # noqa: BLE001 - record per-trial CuTe compiler failures
                    raise_if_fatal_device_context_error(exc)
                    return TrialOutcome("runtime_error", error=str(exc))

            adapter = DiscreteKernelAdapter(
                context=ctx,
                initial_config=plans[0],
                axes=axes,
                config_id_fn=lambda p: stable_id(_serialize(p)),
                serialize_fn=_serialize,
                deserialize_fn=lambda d: SiTUExpertSchedule(**d),
                update_fn=lambda p, k, v: replace(p, **{k: v}),
                evaluator=evaluate,
                rejection_fn=lambda p: (
                    None if p in plans else "Outside grouped schedule space"
                ),
            )
            result = tune_first_hit(
                adapter,
                JsonlTuningStore(output_dir),
                plans,
                policy=FirstHitPolicy(max_trials=max_trials, seconds=time_budget_s),
                progress=progress,
                refine=refine,
            )
            stream.synchronize()
            return result
