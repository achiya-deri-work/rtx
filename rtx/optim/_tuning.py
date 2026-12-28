"""Bounded search of weight preparation kernels on the actual device."""

import hashlib
import json
import os
import statistics
import tempfile
import time
from pathlib import Path

import torch


def _measure(call, repeats, launches=5):
    times = []
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2 * repeats)]
    for i in range(repeats):
        events[2 * i].record()
        for _ in range(launches):
            call()
        events[2 * i + 1].record()
    events[-1].synchronize()
    for i in range(repeats):
        times.append(1000 * events[2 * i].elapsed_time(events[2 * i + 1]) / launches)
    return statistics.median(times)


def _write(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        json.dump(result, stream)
    os.replace(stream.name, path)


def _regional_variants(c):
    from dataclasses import replace

    for ownership in ("cta", "warp"):
        if ownership != c.region_ownership:
            yield replace(c, region_ownership=ownership)
    vector = replace(c.quant, values_per_lane=8, load_bits=128, packed_store_bits=32)
    yield replace(c, quant=vector, region_ownership="cta")
    yield replace(c, quant=vector, region_ownership="warp")


def choose(unit, weights, tuning, memo):
    from .. import fp4

    mode, policy, root = tuning
    if mode == "off" or unit.kind not in ("mxfp8", "nvfp4"):
        return {}
    device = weights[0].device
    key = (
        7,
        unit.kind,
        unit.region,
        unit.interleave,
        tuple(tuple(w.shape) for w in weights),
        torch.cuda.get_device_name(device),
        torch.cuda.get_device_capability(device),
        torch.version.cuda,
        torch.__version__,
    )
    token = hashlib.sha256(repr(key).encode()).hexdigest()
    base = (
        Path(root)
        if root is not None
        else Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "rtx"
    )
    path = base / "optimizer" / (token + ".json")
    options = [(m, None) for m in ("staged", "warp", "direct")]
    if unit.region:
        c = fp4._resolve_forward_config(unit.region)
        options.extend(("staged", v) for v in _regional_variants(c))
    if key not in memo and (mode == "cache" or getattr(policy, "cache_behavior", "reuse") == "reuse"):
        try:
            data = json.loads(path.read_text())
            if (
                isinstance(data, dict)
                and type(data.get("winner")) is int
                and data["winner"] in range(len(options))
                and _valid_record(data, mode, policy, len(options))
            ):
                memo[key] = data
        except (OSError, ValueError):
            pass
    if key in memo:
        unit.mode, unit.writer = options[memo[key]["winner"]]
        return memo[key]
    if mode == "cache":
        return {}
    start = time.monotonic()
    ref = unit.pack(*weights)
    unit.data = tuple(t.clone() for t in ref)

    def write():
        if not unit.publish(*weights):
            for dest, value in zip(unit.data, unit.pack(*weights), strict=True):
                dest.view(torch.uint8).copy_(value.view(torch.uint8))

    times = {}
    for i, (value, writer) in enumerate(options[: policy.max_trials]):
        if i and time.monotonic() - start >= policy.max_seconds:
            break
        unit.mode, unit.writer = value, writer
        write()
        out = unit.data
        if not all(
            torch.equal(a.view(torch.uint8), b.view(torch.uint8)) for a, b in zip(out, ref, strict=True)
        ):
            continue
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            write()
        graph.replay()
        times[i] = _measure(graph.replay, 5)
    winner = min(times, key=times.get)
    if times[winner] >= 0.985 * times[0]:
        winner = 0
    unit.mode, unit.writer = options[winner]
    result = memo[key] = {
        "winner": winner,
        "mode": unit.mode,
        "budget": policy.max_trials,
        "legal": len(options),
        "seconds": time.monotonic() - start,
        "median_us": times,
        "region_ownership": unit.writer.region_ownership if unit.writer else None,
    }
    _write(path, result)
    return result


def _choices(unit, seed, shape):
    from dataclasses import replace

    from .. import fp4
    from ..moe import _config_key, _parse

    yield seed
    if unit.kind == "norm_mx":
        from .. import fp8
        from ..configs.pingpong import pingpong_config

        for mode in ("warp", "direct", "staged"):
            yield seed[0], seed[1], mode
        for raster in ("n", "m"):
            key = fp8._intern_prequant_config(
                replace(
                    fp8.DEFAULT_MXFP8_INFERENCE_CONFIG,
                    gemm=pingpong_config(layout="row_major", raster=raster, swizzle=1),
                )
            )
            yield key, *seed[1:]
            for mode in ("staged", "warp", "direct"):
                yield seed[0], key, mode
    elif unit.kind in ("direct", "rotary", "norm_direct"):
        from ..autotune.eden_projection import _full_n_candidate

        n, k = shape[-2:] if len(shape) == 4 else unit.edge.shape
        # Retention is fixed. Open with the E128 schedules and their
        # isolated changes, then vary traversal and both stream orders.
        large = n >= 2 * k
        front = "k256_full_n" if large else "projection_wide"
        dx = "k256" if large else "projection_wide"
        dw = "plain" if large else "64x128"
        if unit.kind == "rotary":
            for ntiles in (2, 4):
                if shape[0] % (128 * ntiles) == 0:
                    yield *seed[:4], ntiles
        if k % 256 == 0:
            for tile in (front, "k256", "projection_wide", "k256_full_n"):
                if tile != "k256_full_n" or _full_n_candidate(shape[0], k, n):
                    yield tile, *seed[1:]
            if large:
                for rows in (8192, 16384, 4096):
                    if shape[0] > rows and shape[0] % rows == 0:
                        yield ("k256", rows), *seed[1:]
                        if _full_n_candidate(rows, k, n):
                            yield (front, rows), *seed[1:]
        yield "plain", "plain", "plain", "dw_first", *seed[4:]
        for tile in [dx, "k256", "projection_wide", "plain"] if n % 256 == 0 else ["plain"]:
            for order in ("dw_first", "dx_first", "serial"):
                yield "plain", tile, dw, order, *seed[4:]
                if order == "dw_first":
                    yield "plain", tile, "64x128" if large else "plain", order, *seed[4:]
        for tile in ["k256", "projection_wide", "plain"] if n % 256 == 0 else ["plain"]:
            for weight in ("plain", "64x128", "64x64"):
                for order in ("dw_first", "dx_first", "serial"):
                    yield "plain", tile, weight, order, *seed[4:]
    elif unit.kind == "rht16":
        yield (True, "64x128", True, True)
        yield (True, "64x128", False, True)
        yield (False, "", False, False)
    elif unit.kind == "joint_experts":
        plan, shared, _ = seed
        for warps in (4, 2, 8):
            yield replace(plan, scatter_input=True, weights_first=True), shared, warps
    elif unit.kind == "eden_experts":
        if getattr(unit, "delayed", False) and not unit.square:
            # Directional H256 always publishes 128-column panels. Each
            # 128-wide half of dHidden can also feed both gradients at once.
            # Open both scratch widths before spending the budget on strips.
            from ..experimental_situ_eden import _hidden_panel_rows

            paired = replace(seed, adjoint="paired_wide")
            e, d, h = unit.edges[1].shape
            if (
                shape[1] and shape[-1] <= 16 and h == 256
                and _hidden_panel_rows(e * shape[-2], h, d, e)
            ):
                # Compare both changes against the same dY and dX schedule.
                # Token saves can feed a tiled transpose straight from X.
                parent = replace(paired, half_panel=True, dy_tile="64x64x128_stripe64")
                panel = replace(parent, adjoint="paired_panel")
                yield parent
                if unit.save_tokens:
                    yield replace(panel, x_tile="64x64x256")
                    yield replace(parent, x_tile="64x64x256")
                yield panel
            for half in (False, True) if shape[-1] <= 16 else (False,):
                yield replace(paired, half_panel=half, dy_tile="64x64x128_stripe64")
                yield replace(paired, half_panel=half)
                yield replace(paired, half_panel=half, dy_tile="64x64x256")
            for tile in ("64x64x128_stripe64", "64x64x256"):
                yield replace(seed, dy_tile=tile)
            # The optimizer publishes 128-row weight panels. Smaller BF16
            # output slices do not require repacking either orientation.
            if shape[-1] <= 16:
                yield replace(seed, half_panel=True)
                yield replace(seed, half_panel=True, dy_tile="64x64x128_stripe64")
                yield replace(seed, half_panel=True, dy_tile="64x64x256")
            yield replace(seed, gate="pingpong")
            yield replace(seed, adjoint="strips")
            yield replace(seed, down_k128=not seed.down_k128)
            yield replace(seed, dw_k128=not seed.dw_k128)
            for tile in ("64x32x128", "64x64x256"):
                yield replace(seed, x_tile=tile, z_tile=tile)
        if unit.square and unit.rotation == 16 and unit.route_gradient == "hidden":
            for tile in ("64x64x128_stripe64", "64x64x256"):
                yield replace(seed, dy_tile=tile)
                yield replace(seed, dy_tile=tile, adjoint="paired")
        if unit.square:
            yield replace(seed, gate="pingpong")
            yield replace(seed, half_panel=True)
            yield replace(seed, adjoint="paired")
            yield replace(seed, scatter_input=False, weights_first=False)
        yield replace(seed, dx_k128=not seed.dx_k128)
    elif unit.kind == "dense_eden":
        from ._shared_row import RowPlan

        if isinstance(seed, RowPlan):
            yield replace(seed, chunks=1)
            yield replace(seed, down_swizzle=1)
            yield replace(seed, rht128_threads=512)
            yield replace(seed, down_swizzle=2)
            yield replace(seed, gate_path="tma")
            yield replace(seed, transpose_cols=64)
            yield replace(seed, evict_input=False)
            for chunks in (4, 5):
                if shape[0] % (128 * chunks) == 0:
                    yield replace(seed, chunks=chunks)
            return
        if getattr(seed, "prepare_dw", False):
            # Keep draw timing fixed throughout the search. The public
            # policy chooses whether the signs belong to forward or backward.
            for down, gu in (("64x128", "64x128"), ("64x64", "64x128"), ("64x64", "64x64")):
                plan = replace(seed, down_dw_tile=down, gu_dw_tile=gu)
                yield plan
                yield replace(plan, overlap_gu=False)
                yield replace(plan, overlap_down=False, overlap_gu=False)
                yield replace(plan, rht128_threads=512)
            yield replace(seed, x_tile="32x16", z_tile="32x16")
            yield replace(seed, overlap_save=True)
            yield replace(seed, gate_path="pingpong")
            return
        if (
            unit.rotation == 128
            and seed.batch_draws
            and not seed.joint_dy
            and shape[0] % 128 == 0
            and shape[1]
        ):
            from ..experimental_situ_eden import _DENSE_FIELDS, _Dual128Plan

            # Share one BF16 load across dX and dW. Try both CTA sizes
            # coupled to the small dW tiles as well as the original tiles.
            dual = _Dual128Plan(**{k: getattr(seed, k) for k in _DENSE_FIELDS})
            if (
                seed.adjoint_path == "wide_refine" and seed.keep_derivative
                and seed.row_restore and seed.joint_peaks and seed.joint_round
                and seed.gate_path != "standard"
                and all((seed.down_tile, seed.z_tile, seed.gu_tile, seed.x_tile))
            ):
                fork = replace(
                    dual, pack_scales=True, overlap_down=True, overlap_gu=True,
                    down_dw_tile="64x128", gu_dw_tile="64x128",
                )
                yield fork
                yield replace(fork, overlap_gu=False)
                yield replace(fork, down_dw_tile="64x64")
            for threads in (256, 512):
                yield replace(dual, rht128_threads=threads, down_dw_tile="64x64", gu_dw_tile="64x64")
            yield dual
            yield replace(dual, down_dw_tile="64x64", gu_dw_tile="64x128")
            yield replace(dual, down_dw_tile="64x128", gu_dw_tile="64x128")
        if shape[0] % 128 == 0:
            for down, gu in (
                ("64x64", "64x128"),
                ("64x128", "64x128"),
                ("64x64", "64x64"),
                ("64x64", ""),
                ("", "64x128"),
            ):
                yield replace(seed, down_dw_tile=down, gu_dw_tile=gu)
        yield replace(seed, gate_path="pingpong")
        yield replace(seed, down_k128=not seed.down_k128)
        yield replace(seed, dw_k128=not seed.dw_k128)
    elif unit.kind in ("mx_experts", "hybrid_experts"):
        c = _parse(seed)
        for mode in ("warp", "staged", "direct"):
            if mode != c.prepared.transpose_mode:
                yield _config_key(replace(c, prepared=replace(c.prepared, transpose_mode=mode)))
    elif unit.kind in ("nvfp4", "mxfp8"):
        from .. import fp8
        from ..configs.pingpong import pingpong_config

        region, mx = seed

        def schedule(raster, swizzle):
            return fp8._intern_prequant_config(
                replace(
                    fp8.DEFAULT_MXFP8_INFERENCE_CONFIG,
                    gemm=pingpong_config(layout="row_major", raster=raster, swizzle=swizzle),
                )
            )

        # Cross the common traversal orders with both dX/dW execution modes.
        # Every option consumes exactly the same activation and weight bytes.
        variants = [schedule("n", 1), schedule("m", 1)]
        if all(dim % 256 == 0 for p in unit.edges for dim in p.shape):
            variants.append(schedule("n", 2))
        regions = [region]
        if unit.interleave:
            regions.extend([1, 2])
        elif region:
            c = fp4._resolve_forward_config(region)
            regions.extend(fp4._intern_forward_config(z) for z in _regional_variants(c))
        yield region, (mx[0], mx[1], True)
        for dx in variants:
            fwd = dx if unit.kind == "mxfp8" else mx[0]
            yield region, (fwd, dx, True)
            yield region, (fwd, dx, False)
        for r in regions[1:]:
            yield r, (variants[0] if unit.kind == "mxfp8" else mx[0], variants[0], True)
            yield r, mx
        # Test isolated and mixed changes. A large K projection and its
        # transpose need not like the same raster or the same stream count.
        for r in regions:
            for fwd in [mx[0], *variants] if unit.kind == "mxfp8" else [mx[0]]:
                for dx in [mx[1], *variants]:
                    for overlap in (True, False):
                        yield r, (fwd, dx, overlap)


def _trial(run, x, option, edges, route, rng, ref):
    torch.cuda.set_rng_state(rng, x.device)
    y = run(x, option, route)
    values = y if isinstance(y, tuple) else (y,)
    dy = tuple(torch.randn_like(t) for t in values)
    obs = (*(t.detach() for t in values), *torch.autograd.grad(values, edges, dy))
    if ref is not None and not all(torch.equal(a, b) for a, b in zip(obs, ref, strict=True)):
        return None, None
    if not all(t.isfinite().all() for t in obs):
        return None, None
    forward = torch.cuda.CUDAGraph()
    backward = torch.cuda.CUDAGraph()
    stream = torch.cuda.current_stream()
    with torch.cuda.graph(forward, stream=stream):
        y = run(x, option, route)
    forward.replay()
    with torch.cuda.graph(backward, stream=stream):
        torch.autograd.grad(y, edges, dy)
    backward.replay()
    return obs, (_measure(forward.replay, 5), _measure(backward.replay, 5))


def _phase(unit, option, base):
    # Every candidate consumes the same saved tensors. A faster independent
    # backward cannot buy an unrelated slower forward.
    if unit.kind in ("nvfp4", "mxfp8") and isinstance(option, tuple):
        if option[0] == base[0] and option[1][0] == base[1][0]:
            return "backward"
        if option[1][1:] == base[1][1:] and not unit.gate:
            return "forward"
    if unit.kind == "joint_experts":
        return "forward"
    if unit.kind in ("mx_experts", "hybrid_experts"):
        return "backward"
    if unit.kind in ("direct", "rotary", "norm_direct", "norm_mx"):
        return "forward" if option[1:] == base[1:] else "backward" if option[0] == base[0] else "both"
    if unit.kind == "rht16" and option[0] == base[0]:
        return "backward"
    if unit.kind == "dense_eden":
        from ._shared_row import RowPlan

        if isinstance(option, RowPlan):
            if (option.transpose_cols, option.rht128_threads) != (base.transpose_cols, base.rht128_threads):
                return "backward"
            return "forward"
        if getattr(option, "prepare_dw", False):
            if option.overlap_save != base.overlap_save:
                return "forward"
            if (option.x_tile, option.z_tile, option.gate_path) != (base.x_tile, base.z_tile, base.gate_path):
                return "forward"
            return "backward"
        if getattr(option, "rht128_threads", 0) != getattr(base, "rht128_threads", 0):
            return "backward"
        return (
            "backward"
            if (
                option.dw_k128,
                getattr(option, "gu_dw_tile", None),
                getattr(option, "down_dw_tile", None),
            )
            != (base.dw_k128, getattr(base, "gu_dw_tile", None), getattr(base, "down_dw_tile", None))
            else "forward"
        )
    if unit.kind == "eden_experts":
        if option.half_panel != base.half_panel:
            return "both"
        return (
            "forward"
            if option.gate != base.gate or option.down_k128 != base.down_k128
            else "backward"
            if option.dx_k128 != base.dx_k128
            or option.dw_k128 != base.dw_k128
            or option.x_tile != base.x_tile
            or option.z_tile != base.z_tile
            or option.adjoint != base.adjoint
            or option.dy_tile != base.dy_tile
            else "both"
        )
    return "both"


def _best(unit, options, times):
    f, b = times[0]

    def cost(i):
        x, y = times[i]
        phase = _phase(unit, options[i], options[0])
        if phase == "forward":
            return x + b
        if phase == "backward":
            return f + y
        if x > f * 1.015 or y > b * 1.015:
            return float("inf")
        return x + y

    winner = min(times, key=cost)
    return winner if cost(winner) < 0.985 * (f + b) else 0


def _selected(options, data):
    if "phases" in data:
        f, b = data["phases"]
        return options[f][0], *options[b][1:]
    return options[data["winner"]]


def _valid_record(data, mode, policy, size):
    if not isinstance(data, dict):
        return False
    timings = data.get("median_us")
    winner = data.get("winner")
    if type(winner) is not int or winner not in range(size):
        return False
    if not isinstance(timings, dict) or str(winner) not in timings:
        return False
    if "phases" in data:
        phases = data["phases"]
        if (
            not isinstance(phases, list)
            or len(phases) != 2
            or any(type(i) is not int or i not in range(size) or str(i) not in timings for i in phases)
        ):
            return False
    budget = data.get("budget")
    return mode == "cache" or type(budget) is int and budget >= min(policy.max_trials, size)


class ProjectionSearch:
    """Independent timing history for a producer with its own backward contract."""

    def __init__(self, unit, kind, tuning, report):
        self.kind = kind
        self.edges = unit.edges
        self.search = Search(tuning, report)


class Search:
    """Tune only interchangeable consumers of the same publication format."""

    def __init__(self, tuning, results):
        self.mode, self.policy, self.root = tuning
        self.results = results
        self.by_shape = {}
        self.gradients = {}

    def dw(self, x, edge, seed, *, transpose=None):
        shape = (x.size(0), edge.size(0), edge.size(1))
        if shape in self.gradients:
            return self.gradients[shape]
        if (
            self.mode == "off"
            or torch.compiler.is_compiling()
            or not torch.is_grad_enabled()
            or torch.cuda.is_current_stream_capturing()
        ):
            return seed
        with torch.cuda.device(x.device):
            parent = torch.cuda.current_stream()
            stream = torch.cuda.Stream()
            stream.wait_stream(parent)
            try:
                with torch.cuda.stream(stream):
                    self.gradients[shape] = _dw_search(x.detach(), edge, self, transpose)
            finally:
                parent.wait_stream(stream)
        return self.gradients[shape]

    def select(self, unit, x, seed, run, route=None, *, joined=None):
        shape = (x.numel() // x.size(-1), x.requires_grad)
        if joined is not None:
            shape += tuple(joined.shape)
        if route is not None:
            shape += (len(route), route[0].size(1), route[2].size(1))
        if shape in self.by_shape:
            return self.by_shape[shape]
        if (
            self.mode == "off"
            or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing()
        ):
            return seed
        if torch.is_inference_mode_enabled():
            return seed
        with torch.cuda.device(x.device):
            parent = torch.cuda.current_stream()
            stream = torch.cuda.Stream()
            stream.wait_stream(parent)
            try:
                with torch.cuda.stream(stream):
                    chosen = self._search(unit, x, seed, run, route, shape, joined)
            finally:
                parent.wait_stream(stream)
        self.by_shape[shape] = chosen
        return chosen

    def _search(self, unit, x, seed, run, route, shape, joined):

        options = []
        for option in _choices(unit, seed, shape):
            if option not in options:
                options.append(option)
        if len(options) == 1:
            return seed
        description = repr(options)
        if getattr(unit, "save_tokens", False):
            description += ":saved_input=token"
        if unit.kind == "joint_experts":
            description += f":saved_tokens={unit.routed.save_tokens}:shared_rht={unit.dense.pair.rotation}"
        if unit.kind in ("mxfp8", "nvfp4"):
            description = description.replace(unit.mx, "default-gemm")
        context = (
            7,
            unit.kind,
            tuple(tuple(p.shape) for p in unit.edges),
            shape,
            description,
            getattr(self.policy, "allow_bf16_dw", True),
            getattr(unit, "gate", None),
            getattr(unit, "activation", None),
            getattr(unit, "policy", None),
            getattr(unit, "rotation", None),
            getattr(unit, "route_gradient", None),
            getattr(unit, "delayed", False),
            torch.cuda.get_device_name(),
            torch.cuda.get_device_capability(),
            torch.version.cuda,
            torch.__version__,
        )
        token = hashlib.sha256(repr(context).encode()).hexdigest()
        root = self.root or Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "rtx"
        path = Path(root) / "optimizer" / (token + ".json")
        try:
            data = json.loads(path.read_text())
            if (
                isinstance(data, dict)
                and type(data.get("winner")) is int
                and data["winner"] in range(len(options))
                and _valid_record(data, self.mode, self.policy, len(options))
                and (self.mode == "cache" or getattr(self.policy, "cache_behavior", "reuse") == "reuse")
            ):
                self.results[str(shape)] = data
                return _selected(options, data)
        except (ValueError, OSError, KeyError, TypeError):
            pass
        if self.mode == "cache":
            return seed
        start = time.monotonic()
        times = {}
        rejected = {}
        ref = None
        if route is not None:
            route = tuple(t.detach() if isinstance(t, torch.Tensor) else t for t in route)
            route = (route[0], route[1].requires_grad_(), *route[2:])
        # Use isolated leaves. No parameter .grad or caller RNG changes.
        edges = getattr(unit, "consumer_edges", unit.edges) if route is None else (*unit.edges, route[1])
        if joined is not None:
            edges = (joined,)
        with torch.random.fork_rng(devices=[x.device]), torch.enable_grad():
            x = x.detach().requires_grad_(x.requires_grad)
            if x.requires_grad:
                edges = (x, *edges)
            rng = torch.cuda.get_rng_state(x.device)
            for i, option in enumerate(options[: self.policy.max_trials]):
                if i and time.monotonic() - start >= self.policy.max_seconds:
                    break
                try:
                    obs, us = _trial(run, x, option, edges, route, rng, ref)
                except (ValueError, NotImplementedError) as exc:
                    if not i:
                        raise
                    rejected[i] = str(exc)
                    continue
                if us is None:
                    if not i:
                        raise ValueError("Nonfinite packed training reference")
                    rejected[i] = "different output or gradients"
                    continue
                if not i:
                    ref = obs
                times[i] = us
        winner = _best(unit, options, times)
        if unit.kind in ("direct", "rotary", "norm_direct", "norm_mx"):
            # The two phases exchange identical operands. Compose their
            # independently verified winners without paying a Cartesian search.
            f, b = times[0]
            forward = min((i for i in times if options[i][1:] == seed[1:]), key=lambda i: times[i][0])
            backward = min((i for i in times if options[i][0] == seed[0]), key=lambda i: times[i][1])
            forward = forward if times[forward][0] < 0.985 * f else 0
            backward = backward if times[backward][1] < 0.985 * b else 0
            winner = forward or backward
        result = {
            "winner": winner,
            "median_us": times,
            "rejected": rejected,
            "budget": self.policy.max_trials,
            "legal": len(options),
            "seconds": time.monotonic() - start,
        }
        if unit.kind in ("direct", "rotary", "norm_direct", "norm_mx"):
            result["phases"] = [forward, backward]
        self.results[str(shape)] = result
        _write(path, result)
        return _selected(options, result)


def _close_times(times):
    # Short graph windows can tie at the timer resolution. Keep the second
    # round bounded, even when many schedules are effectively identical.
    best = min(times.values())
    return [i for i in sorted(times, key=times.get)[:3] if times[i] <= best * 1.035]


def _dw_search(x, edge, search, transpose):
    """Screen dW alone. Resolve ties under overlap when resident dX operands exist."""

    from .._bwd_search import backward_structural_seeds, bf16_dw_challenger
    from ..fp8_bwd import (
        _default_bwd_config,
        _intern_bwd_config,
        _mxfp8_dw_compiler_visible,
    )
    from ..kernels.mxfp8 import MXFP8Problem
    from ..kernels.mxfp8_bwd import BF16_DW_BACKEND

    m, n, k = x.size(0), edge.size(0), edge.size(1)
    prob = MXFP8Problem(m, n, k)
    base = _default_bwd_config(prob)
    policy = search.policy
    count = getattr(policy, "max_trials", 16)
    bf16 = getattr(policy, "allow_bf16_dw", True)
    device = torch.cuda.get_device_properties(x.device)
    context = (
        5,
        transpose is not None,
        m,
        n,
        k,
        device.name,
        device.multi_processor_count,
        torch.version.cuda,
        torch.__version__,
        bf16,
    )
    root = search.root or Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "rtx"
    path = Path(root) / "optimizer" / (hashlib.sha256(repr(context).encode()).hexdigest() + ".json")
    configs = [base]
    for c in backward_structural_seeds(prob, base, sm_count=device.multi_processor_count):
        if not any(c.dw == old.dw for old in configs):
            configs.append(c)
    # Fused split schedules with very few rows per split have high
    # reduction costs. Keep them available after the unsplit/packed trials.
    configs[1:] = sorted(configs[1:], key=lambda c: c.dw.backend == "fused")
    if bf16:
        configs.insert(1, bf16_dw_challenger(base))
    report = f"dw_{m}_{n}_{k}"
    try:
        result = json.loads(path.read_text())
        index = result["winner"]
        if (
            type(index) is int
            and index in range(len(configs))
            and _valid_record(result, search.mode, search.policy, len(configs))
            and getattr(policy, "cache_behavior", "reuse") == "reuse"
        ):
            search.results[report] = result
            return _intern_bwd_config(configs[index])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if search.mode == "cache":
        return _intern_bwd_config(base)
    times = {}
    start = time.monotonic()
    with torch.random.fork_rng(devices=[x.device]), torch.no_grad():
        dy = torch.randn((m, n), device=x.device, dtype=x.dtype)
        ref = None
        for i, c in enumerate(configs[:count]):
            if i and time.monotonic() - start >= policy.max_seconds:
                break
            key = _intern_bwd_config(c)
            y = _mxfp8_dw_compiler_visible(dy, x, edge, key)
            if i == 0:
                ref = y.float()
            target = dy.T @ x if c.dw.backend == BF16_DW_BACKEND else ref
            if not y.isfinite().all():
                continue
            if (y.float() - target).norm() > target.float().norm() * 0.005:
                continue
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                _mxfp8_dw_compiler_visible(dy, x, edge, key)
            graph.replay()
            times[i] = _measure(graph.replay, 5)
        if not times:
            raise ValueError("No finite weight gradient candidate")
        finalists = _close_times(times)
        confirmation = {}
        if len(finalists) > 1 and time.monotonic() - start < policy.max_seconds:
            # A split that ties in isolation can monopolize SMs while dX waits.
            # Use the actual packed transpose with a common training dX schedule.
            if transpose is not None:
                from dataclasses import replace

                from .. import fp8
                from ..configs.pingpong import pingpong_config
                from ._linear import _parallel

                dx = fp8._intern_prequant_config(
                    replace(
                        fp8.DEFAULT_MXFP8_INFERENCE_CONFIG,
                        gemm=pingpong_config(layout="row_major", raster="n", swizzle=1),
                    )
                )

            def confirm(key):
                if transpose is None:
                    return _mxfp8_dw_compiler_visible(dy, x, edge, key)
                return _parallel(dy, x, edge, *transpose, dx, key)

            graphs = {}
            for i in finalists:
                key = _intern_bwd_config(configs[i])
                # Earlier trials may have evicted the shape-specific runner.
                confirm(key)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    confirm(key)
                graphs[i] = graph
                graph.replay()
            for i in finalists:
                confirmation[i] = [_measure(graphs[i].replay, 3, 32)]
            for i in reversed(finalists):
                confirmation[i].append(_measure(graphs[i].replay, 3, 32))
    winner = (
        min(confirmation, key=lambda i: statistics.mean(confirmation[i]))
        if confirmation
        else min(times, key=times.get)
    )
    config = configs[winner]
    result = {
        "winner": winner,
        "median_us": times,
        "backend": config.dw.backend,
        "confirmation_us": confirmation,
        "confirmation_overlap": bool(confirmation) and transpose is not None,
        "budget": count,
        "legal": len(configs),
        "seconds": time.monotonic() - start,
        "parts": config.dw.split_reduction,
    }
    search.results[report] = result
    _write(path, result)
    return _intern_bwd_config(config)


def choose_gram(search, master, options):
    """Reject even one changed BF16 result. Confirm close timings on a warm GPU."""
    from ..kernels.mxfp8_saved import launch

    batch, r, c = master.shape
    props = torch.cuda.get_device_properties(master.device)
    key = (
        "packed-gram-v1",
        tuple(master.shape),
        options,
        props.name,
        props.multi_processor_count,
        torch.version.cuda,
        torch.__version__,
    )
    token = hashlib.sha256(repr(key).encode()).hexdigest()
    root = search.root or Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "rtx"
    path = Path(root) / "optimizer" / (token + ".json")
    try:
        data = json.loads(path.read_text())
        if (
            _valid_record(data, search.mode, search.policy, len(options))
            and "phases" not in data
            and (search.mode == "cache" or search.policy.cache_behavior == "reuse")
        ):
            return data
    except (ValueError, OSError, TypeError):
        pass
    if search.mode == "cache":
        return {}
    start = time.monotonic()
    # Exercise the real matrix count and strides. No gradients or optimizer
    # state participate in timing. A fixed probe also covers zero-init banks.
    rng = torch.Generator(device=master.device).manual_seed(27131)
    x = torch.randn(master.shape, device=master.device, dtype=torch.bfloat16, generator=rng).view(
        torch.int32
    )
    out = x.new_empty(batch, min(r, c), min(r, c) // 2)

    def run(i):
        launch(options[i], batch, 1, x, out)

    times = {}
    rejected = []
    for i in range(min(len(options), search.policy.max_trials)):
        if i and time.monotonic() - start >= search.policy.max_seconds:
            break
        run(i)
        if i == 0:
            ref = out.clone()
        elif not torch.equal(out, ref):
            rejected.append(i)
            continue
        times[i] = _measure(lambda i=i: run(i), 5)
    best = min(times, key=times.get)
    confirm = {}
    if best and times[best] < 0.985 * times[0]:
        samples = {0: [], best: []}
        for j in [0, best, best, 0, best, 0, 0, best]:
            samples[j].append(_measure(lambda j=j: run(j), 3))
        confirm = {k: statistics.median(v) for k, v in samples.items()}
    winner = best if confirm and confirm[best] < 0.985 * confirm[0] else 0
    data = {
        "winner": winner,
        "median_us": times,
        "confirmation_us": confirm,
        "rejected": rejected,
        "budget": search.policy.max_trials,
        "selected": repr(options[winner]),
        "seconds": time.monotonic() - start,
    }
    _write(path, data)
    return data
