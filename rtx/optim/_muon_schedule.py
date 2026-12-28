"""Captured, exact five-step Muon schedules for packed expert publication."""

import statistics
from dataclasses import dataclass, replace

import torch

from ..kernels.expert_gram_sym import SymGram
from ..kernels.expert_muon import FinishNorm, FullMomentum, NormMomentum, StreamMomentum
from ..kernels.expert_muon_apply import BF16Apply
from ..kernels.mxfp8_saved import launch
from . import _gram


@dataclass(frozen=True)
class Schedule:
    chunk: int = 0  # logical matrices per momentum launch, zero means serial
    split: bool = False
    early: bool = False
    partial: bool = False
    columns: int = 2
    stages: int = 3
    fit: int = 2
    publish_stages: int = 3
    poly_stages: int = 2
    poly_warps: int = 4
    stream_grad: bool = False
    vector_apply: bool = False


def norm_parts(device, experts, hidden, width):
    # Match the ATen grid including its global reduction partitions. Other
    # matrix counts, SM counts and Torch revisions use vector_norm directly.
    props = torch.cuda.get_device_properties(device)
    if (
        (experts, hidden, width) == (100, 256, 1024)
        and (props.major, props.minor, props.multi_processor_count) == (12, 0, 170)
        and str(torch.__version__) == "2.15.0+cu132"
        and torch.version.cuda == "13.2"
    ):
        return 3, 6
    return 0, 0


def options(group):
    p = group.writers[1][0]
    e, d, h = p.shape
    chunk = max(2, 524288 // (d * h))
    base = Schedule(chunk=chunk, split=True)
    pipeline = replace(base, poly_stages=3, stages=4)
    plans = [
        Schedule(),
        base,
        pipeline,
        replace(base, split=False),
        replace(base, chunk=0),
        replace(base, poly_stages=3),
        replace(base, stages=4),
        replace(pipeline, fit=1),
    ]
    if (e, h, d) == (100, 256, 1024) and not isinstance(group, _MXGroup):
        # Try the combination and both controls before the wider pipeline sweep.
        plans[3:3] = [
            replace(pipeline, stream_grad=True, vector_apply=True),
            replace(pipeline, stream_grad=True),
            replace(pipeline, vector_apply=True),
        ]
    if norm_parts(p.device, e, h, d)[0]:
        plans.extend([replace(base, chunk=n, partial=True) for n in (100, 50, 0, 25)])
    plans.extend(
        [
            replace(base, early=True),
            replace(base, chunk=chunk * 2),
            replace(base, chunk=max(1, chunk // 2)),
            replace(base, fit=1),
            replace(base, columns=1),
            replace(base, publish_stages=4),
            replace(base, poly_warps=2),
            replace(base, stages=4, publish_stages=4, fit=1),
            replace(base, poly_stages=3, poly_warps=2),
            replace(base, chunk=chunk * 3, early=True),
            replace(base, columns=1, stages=4, fit=1),
            replace(base, poly_stages=4),
        ]
    )
    return tuple(plans)


@dataclass
class _MXBank:
    master: torch.Tensor
    gram: SymGram | None
    m: torch.Tensor | None = None


class _MXGroup:
    """Keep the ordinary MXFP8 publisher and two reusable BF16 staging banks."""

    def __init__(self, units, writers):
        self.units = units
        self.writers = writers
        self.schedule = None

    @classmethod
    def eligible(cls, opt):
        # Other learning rules can have different rates for the two orientations.
        cfg = opt.param_groups[0]
        if cfg["ns_steps"] != 5 or cfg["adjust_lr_fn"] != "match_rms_adamw":
            return None
        units = [u for u in opt._units if u.kind == "mx_experts"]
        if len(units) < 2:
            return None
        e, d, h = units[0].edges[1].shape
        if h not in (128, 256) or d not in (512, 768, 1024) or 2 * e > 65535:
            return None
        writers = []
        for unit in units:
            gu, down = unit.edges
            if gu.shape != (e, 2 * h, d) or down.shape != (e, d, h):
                return None
            for p in unit.edges:
                writers.append(
                    (p, _MXBank(opt._slots[p].master, opt._gram_plans.get(p)))
                )
        return cls(units, writers)

    def publish(self, layer, weights):
        unit = self.units[layer]
        if not unit.publish(*weights):
            for dst, src in zip(unit.data, unit.pack(*weights), strict=True):
                dst.view(torch.uint8).copy_(src.view(torch.uint8))

    def advance(self, clip, rates):
        # Serial control for the scratch benchmark.
        for i, (p, w) in enumerate(self.writers):
            if not i % 2:
                weights = []
            x = torch.empty_like(p.grad)
            launch(FullMomentum(), x.numel(), 1, w.m, p.grad, clip, x)
            weights.append(torch.empty_like(x))
            if not i % 2:
                x = x.view(-1, p.size(1) // 2, p.size(2))
            _gram.symmetric(x, w.master, weights[-1], rates, gram=w.gram)
            if i % 2:
                self.publish(i // 2, weights)

    def capture(self, opt, banks):
        cfg = opt.param_groups[0]
        if (
            self.schedule is None
            or cfg["ns_steps"] != 5
            or cfg["adjust_lr_fn"] != "match_rms_adamw"
            or any(p not in banks for p, _ in self.writers)
        ):
            return ()
        for p, w in self.writers:
            w.m = opt.state[p]["momentum_buffer"]
        clip, rates = banks[self.writers[0][0]]
        try:
            advance(self, clip, rates, self.schedule, self.worker)
        finally:
            for _, w in self.writers:
                w.m = None
        return self.units


def advance(group, clip, rates, plan, worker, *, split_hidden=False):
    """Run under graph capture. No optimizer addresses live in a schedule."""
    main = torch.cuda.current_stream(clip.device)
    if plan.chunk and worker == main:
        raise RuntimeError("Muon overlap requires a separate stream")
    e, d, h = group.writers[1][0].shape
    mx = isinstance(group, _MXGroup)
    if split_hidden:
        if mx or (h, d) != (256, 1024) or plan.partial or plan.chunk % 2:
            raise ValueError("Block Muon needs H256 D1024 with whole down matrices per chunk")
        h = 128
        e *= 2
    elements = h * d
    parts = norm_parts(clip.device, e, h, d) if plan.partial else (0, 0)
    # Alternating slots are allocated on the stream that joins the work.
    # The worker waits until the previous user of its slot has published.
    work = [
        torch.empty_like(p.grad).view(-1, d if i else h, h if i else d)
        for i, (p, _) in enumerate(group.writers[:2])
    ]
    if mx:
        weights = [torch.empty_like(p.grad) for p, _ in group.writers[:2]]
    partials = [
        clip.new_empty((len(x), k, 16)) if k else None
        for x, k in zip(work, parts, strict=True)
    ]

    def normalize(slot):
        x = work[slot]
        denom = None
        if parts[slot]:
            denom = x.new_empty(len(x))
            launch(FinishNorm(parts[slot]), len(x), 1, partials[slot], denom)
        _gram.normalize(x, denom)

    def prepare(i, chunk):
        p, w = group.writers[i]
        slot = i % 2
        x = work[slot]
        m, grad = w.m.view_as(x), p.grad.view_as(x)
        k = parts[slot]
        op = NormMomentum(k, elements=elements) if k else FullMomentum(
            split_width=d if split_hidden and slot else 0
        )
        if plan.stream_grad and not (split_hidden and slot):
            if k or x[0].numel() % 2048:
                raise ValueError("Streaming momentum requires whole aligned matrices and separate norms")
            op = StreamMomentum()
        for j in range(0, len(x), chunk):
            sl = slice(j, j + chunk)
            extra = (partials[slot][sl],) if k else ()
            launch(op, x[sl].numel(), 1, m[sl], grad[sl], clip, x[sl], *extra)
        if plan.early:
            normalize(slot)

    poly = SymGram(
        rows=h,
        width=h,
        bf16=True,
        poly=True,
        stages=plan.poly_stages,
        warps=plan.poly_warps,
        single_barrier=plan.poly_stages > 2,
    )
    for i, (_, w) in enumerate(group.writers):
        if not plan.chunk or i == 0:
            prepare(i, 2 * e)
        else:
            main.wait_stream(worker)
        if not plan.early:
            normalize(i % 2)
        if plan.chunk and i + 1 < len(group.writers):
            worker.wait_stream(main)
            with torch.cuda.stream(worker):
                prepare(i + 1, plan.chunk)
        op = BF16Apply(
            down=bool(i % 2),
            hidden=h,
            width=d,
            columns=plan.columns,
            stages=plan.stages,
            single_barrier=True,
            vector_store=plan.vector_apply,
        )
        if mx:
            writer = BF16Apply(
                down=bool(i % 2),
                hidden=h,
                width=d,
                columns=2,
                stages=plan.publish_stages,
                single_barrier=True,
                collect_peaks=False,
                publish_unroll=8,
            )
        else:
            writer = replace(w.writer, fit_unroll=plan.fit, stages=plan.publish_stages,
                             hidden=h, split_hidden=split_hidden)
        gram = getattr(w, "gram", None)
        if split_hidden and gram is not None:
            gram = replace(gram, rows=h)
        _gram.symmetric(
            work[i % 2],
            w.master,
            weights[i % 2] if mx else w.payload,
            rates,
            writer=writer,
            peaks=None if mx else w.peaks,
            gram=gram,
            normalized=True,
            segment=e if plan.split else 0,
            apply=op,
            poly=poly,
        )
        if mx and i % 2:
            group.publish(i // 2, weights)
    if mx:
        return
    launch(
        group.kernel,
        len(group.writers),
        1,
        group.peaks,
        group.scratch,
        group.outer,
        group.flags,
    )


def _scratch(group):
    """Use at most two independent layer pairs. Never capture a model write."""
    from ._publication import Group

    rng = torch.Generator(device=group.writers[0][0].device).manual_seed(8127)
    entries = []
    for p, _ in group.writers[:4]:
        master = torch.empty_like(p, dtype=torch.float32).normal_(
            std=0.02, generator=rng
        )
        edge = torch.empty_like(p)
        edge.grad = torch.empty_like(p).normal_(std=0.001, generator=rng)
        entries.append((edge, master))
    if isinstance(group, _MXGroup):
        from copy import copy

        units = [copy(u) for u in group.units[:2]]
        for unit in units:
            unit.data = tuple(torch.empty_like(t) for t in unit.data)
        probe = _MXGroup(units, [(p, _MXBank(master, None)) for p, master in entries])
    else:
        probe = Group(entries, True)
    for (_, w), (_, source) in zip(probe.writers, group.writers):
        w.m = torch.empty_like(w.master).normal_(std=0.00035, generator=rng)
        w.gram = getattr(source, "gram", None)
    return probe


def _capture(probe, plan, worker, clip, rates):
    def call():
        if plan == Schedule():
            probe.advance(clip, rates)
        else:
            advance(probe, clip, rates, plan, worker)

    call()  # compile before capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    return graph


def _bank_trials(group, plans, budget, deadline):
    import time

    probe = _scratch(group)
    worker = torch.cuda.Stream(device=group.writers[0][0].device)
    master = group.writers[0][1].master
    clip = master.new_tensor([0.82])
    rates = master.new_tensor([0.999997, -0.00192])
    mutable = [t for _, w in probe.writers for t in (w.master, w.m)]
    outputs = list(mutable)
    if isinstance(probe, _MXGroup):
        outputs.extend(t.view(torch.uint8) for u in probe.units for t in u.data)
    else:
        mutable.extend(w.next for _, w in probe.writers)
        outputs.extend(t for _, w in probe.writers for t in (w.payload, w.peaks))
        outputs.extend((probe.flags, probe.outer))
    saved = [t.clone() for t in mutable]

    def restore():
        for t, value in zip(mutable, saved, strict=True):
            t.copy_(value)

    def time_one(graph):
        restore()
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        return 1000 * start.elapsed_time(end)

    timings, rejected = {}, []
    best = 0
    for i, plan in enumerate(plans[:budget]):
        if i and time.monotonic() >= deadline:
            break
        restore()
        graph = _capture(probe, plan, worker, clip, rates)
        time_one(graph)
        if i == 0:
            reference = [t.clone() for t in outputs]
            control = candidate = graph
        elif not all(
            torch.equal(a, b) for a, b in zip(reference, outputs, strict=True)
        ):
            rejected.append(i)
            continue
        timings[i] = statistics.median(time_one(graph) for _ in range(3))
        if timings[i] < timings[best]:
            best, candidate = i, graph

    confirm = {}
    if best:
        samples = {0: [], best: []}
        for j in (0, best, best, 0, best, 0, 0, best):
            samples[j].append(time_one(candidate if j else control))
        confirm = {j: statistics.median(v) for j, v in samples.items()}
    return timings, rejected, confirm


def _select(search, device, context, options, trials):
    import hashlib
    import json
    import os
    import time
    from pathlib import Path

    from ..kernels._expert_cache import _target
    from ._tuning import _valid_record, _write

    props = torch.cuda.get_device_properties(device)
    key = (
        "muon-schedule-v1",
        context,
        options,
        props.name,
        props.multi_processor_count,
        _target(),
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
    )
    root = (
        search.root
        or Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "rtx"
    )
    path = (
        Path(root)
        / "optimizer"
        / (hashlib.sha256(repr(key).encode()).hexdigest() + ".json")
    )
    if search.mode == "cache" or search.policy.cache_behavior == "reuse":
        try:
            data = json.loads(path.read_text())
            if (
                _valid_record(data, search.mode, search.policy, len(options))
                and data.get("selected") == repr(options[data["winner"]])
                and data["winner"] not in data["rejected"]
            ):
                return data
        except (KeyError, TypeError, ValueError, OSError):
            pass
    if search.mode == "cache" or search.policy.max_trials < 2:
        return {}
    start = time.monotonic()
    try:
        times, rejected, confirm = trials(
            search.policy.max_trials, start + search.policy.max_seconds
        )
    except torch.cuda.OutOfMemoryError:
        # Never replace a usable schedule with an incomplete scratch probe.
        return {}
    best = min(times, key=times.get)
    winner = best if confirm and confirm[best] < 0.985 * confirm[0] else 0
    record = {
        "winner": winner,
        "selected": repr(options[winner]),
        "median_us": times,
        "confirmation_us": confirm,
        "rejected": rejected,
        "budget": len(times) + len(rejected),
        "seconds": time.monotonic() - start,
    }
    _write(path, record)
    return record


def tune_banks(opt, search):
    group = opt._delayed
    if group is None:
        group = opt._mx_schedule = _MXGroup.eligible(opt)
    if group is None or len(group.writers) < 4:
        return
    plans = options(group)
    name = "delayed"
    if isinstance(group, _MXGroup):
        name = "mx_experts"
        plans = tuple(p for p in plans if p.fit == 2)
    context = (
        name,
        tuple(u.key for u in group.units) if isinstance(group, _MXGroup) else None,
        len(group.writers),
        tuple((tuple(p.shape), getattr(w, "gram", None)) for p, w in group.writers[:2]),
    )
    record = _select(
        search,
        opt._device,
        context,
        plans,
        lambda budget, deadline: _bank_trials(group, plans, budget, deadline),
    )
    group.schedule = None
    if record:
        opt.muon_results[name] = record
        if record["winner"]:
            group.schedule = plans[record["winner"]]
            group.worker = torch.cuda.Stream(device=opt._device)


def _square_trials(device, count, d, steps, plans, budget, deadline):
    import time

    from ._tuning import _measure

    rng = torch.Generator(device=device).manual_seed(8128)
    x = torch.randn((count, d, d), dtype=torch.bfloat16, device=device, generator=rng)
    x = x / x.norm(dim=(1, 2), keepdim=True).clamp_min_(1e-7)

    def run(j):
        return _gram.dense_solve(x, steps, plans[j])

    reference = run(0)
    times, rejected = {}, []
    for i in range(min(budget, len(plans))):
        if i and time.monotonic() >= deadline:
            break
        if not torch.equal(reference, run(i)):
            rejected.append(i)
            continue
        times[i] = _measure(lambda i=i: run(i), 4, 2)
    best = min(times, key=times.get)
    confirm = {}
    if best:
        samples = {0: [], best: []}
        for i in (0, best, best, 0, best, 0, 0, best):
            samples[i].append(_measure(lambda i=i: run(i), 3, 2))
        confirm = {i: statistics.median(v) for i, v in samples.items()}
    return times, rejected, confirm


def tune_squares(opt, search):
    from collections import Counter

    opt._square_plans = {}
    steps = opt.param_groups[0]["ns_steps"]
    sizes = Counter()
    for p, slot in opt._slots.items():
        r, c = _gram._shape(p, slot)
        if p.ndim == 2 and r == c and r in (512, 768, 1024):
            sizes[r, p.size(0)] += 1
    for (d, rows), n in sizes.items():
        if n < 2:
            continue
        chunk = min(32, 2**24 // (rows * d))
        for start in range(0, n, chunk):
            count = min(chunk, n - start) * (rows // d)
            if (count, d) in opt._square_plans:
                continue
            gram = SymGram(rows=d, width=d, bf16=True, stages=3, single_barrier=True)
            plans = [None, (gram, replace(gram, poly=True))]
            record = _select(
                search,
                opt._device,
                ("square", count, d, steps),
                plans,
                lambda budget, deadline, count=count, d=d, plans=plans: _square_trials(
                    opt._device, count, d, steps, plans, budget, deadline
                ),
            )
            if record:
                opt.muon_results[f"square.{count}.{d}"] = record
                opt._square_plans[count, d] = plans[record["winner"]]
