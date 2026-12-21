"""Private first-hit selection for direct full-width BF16 Muon on SM120."""

import statistics
from dataclasses import asdict, dataclass, replace

import torch

from rtx.autotune.core import stable_id
from rtx.autotune.winners import (
    load_runtime_winner,
    runtime_winner_key,
    save_runtime_winner,
)
from rtx.kernels.expert_gram_sym import SymGram
from rtx.kernels.expert_muon import (
    FinishNorm,
    FullMomentum,
    FullPublish,
    NormalizeBF16,
    NormMomentum,
)
from rtx.kernels.expert_muon_apply import BF16Apply
from rtx.kernels.mxfp8 import MXFP8Problem
from rtx.kernels.mxfp8_saved import launch

REVISION = 3


@dataclass(frozen=True)
class Schedule:
    columns: int
    gram_stages: int
    gram_k: int = 32
    gram_warps: int = 4
    poly_stages: int = 2
    apply_stages: int = 4
    publish_unroll: int = 0
    publish_stages: int = 4
    norm_parts: int = 0
    min_blocks: int = 0
    vector_div: int = 0
    overlap_apply: int = 0
    overlap_poly: int = 0

    @classmethod
    def from_cache(cls, data):
        if data.keys() != cls.__dataclass_fields__.keys() or any(
            type(v) is not int for v in data.values()
        ):
            raise ValueError("Malformed Muon schedule")
        return cls(**data)


def candidates(down, norm_parts):
    """Bounded full schedules, anchored on the previous implementation."""
    base = Schedule(1 if down else 2, 4 if down else 3)
    publish = replace(base, publish_unroll=4)
    prior = replace(publish, norm_parts=norm_parts, publish_unroll=4 if down else 2)
    combined = replace(
        prior,
        vector_div=1,
        overlap_apply=1,
        overlap_poly=1,
        poly_stages=3,
        apply_stages=4 if down else 3,
    )
    choices = [base, publish, replace(base, norm_parts=norm_parts), prior, combined]
    choices.extend(
        replace(combined, **kwargs)
        for kwargs in (
            {"vector_div": 0},
            {"overlap_apply": 0},
            {"overlap_poly": 0, "poly_stages": 2},
            {"norm_parts": 0},
            {"publish_unroll": 8},
            {"columns": 3 - base.columns},
            {"apply_stages": 7 - combined.apply_stages},
            {"gram_stages": 7 - base.gram_stages},
            {"gram_stages": 3, "gram_k": 64},
            {"gram_stages": 3, "gram_warps": 2},
            {"min_blocks": 2},
            {"min_blocks": 3},
        )
    )
    if down:
        choices.append(replace(combined, norm_parts=0, publish_unroll=8))
    return tuple(dict.fromkeys(choices))


def norm_partitions(device, down):
    # Reproduce the observed ATen NormTwoOps split only on the measured
    # toolchain and SM count. Other configurations retain torch.norm.
    props = torch.cuda.get_device_properties(device)
    if (
        str(torch.__version__) == "2.15.0+cu132"
        and torch.version.cuda == "13.2"
        and props.multi_processor_count == 170
        and (props.major, props.minor) == (12, 0)
    ):
        return 9 if down else 5
    return 0


def _momentum(m, grad, clip, x, parts, chunk):
    partial = m.new_empty(len(x), parts, 16) if parts else None
    # Never split a logical matrix or change the per-matrix norm tree.
    for start in range(0, len(x), chunk):
        sl = slice(start, start + chunk)
        out = x[sl]
        args = (m.view(len(x), -1)[sl], grad.view(len(x), -1)[sl], clip, out)
        if parts:
            launch(NormMomentum(parts), out.numel(), 1, *args, partial[sl])
        else:
            launch(FullMomentum(), out.numel(), 1, *args)
    return partial


def prepare_direction(schedule, m, grad, clip, x):
    partial = _momentum(m, grad, clip, x, schedule.norm_parts, len(x))
    _normalize(schedule, x, partial)


def _normalize(schedule, x, partial):
    parts = schedule.norm_parts
    if parts:
        denom = x.new_empty(len(x), 1, 1)
        launch(FinishNorm(parts), len(x), 1, partial, denom)
    else:
        denom = x.norm(dim=(1, 2), keepdim=True).clamp_min_(1e-7)
    if schedule.vector_div:
        launch(NormalizeBF16(), len(x), 1, x.view(torch.int32), denom)
    else:
        x.div_(denom)


def _workspace(grad, down):
    shape = (60, 768, 256) if down else (120, 256, 768)
    x = grad.new_empty(shape)
    g = x.new_empty(len(x), 256, 256)
    return x, g, torch.empty_like(g), torch.empty_like(x)


@dataclass(frozen=True)
class PairSchedule:
    """Experimental final two iterations. Independent of the BF16 tuner."""

    stages: int = 3
    overlap: bool = True
    warps: int = 4
    k_step: int = 32
    gram_stages: int = 3
    dense_stages: int = 3
    dense_overlap: bool = True
    fit: str = "current"
    mirror: bool = False


def paired_tail(pair, schedule, down, x, g, s, scratch, master, model, peaks, rates):
    """Use the dead wide buffer for three independent square temporaries."""
    n = len(x)
    h, v, w = scratch.view(3, n, 256, 256).unbind()

    def run(op, *args):
        launch(op, n, 1, *(a.view(torch.int32) for a in args))

    run(
        SymGram(
            tall=down, stages=pair.gram_stages, k_step=pair.k_step, pair_stage="gram"
        ),
        x,
        g,
    )
    for stage, args in (("h", (g, h)), ("v", (h, v, g, s)), ("w", (v, w, g, h))):
        run(
            SymGram(
                width=256,
                stages=pair.stages,
                single_barrier=pair.overlap,
                warps=pair.warps,
                pair_stage=stage,
                fit=pair.fit,
            ),
            *args,
        )
    # A split publisher writes its wide output into scratch. Keep Q out of
    # that storage until every CTA of the wide product has read it.
    q = h if schedule.publish_unroll else torch.empty_like(g)
    # In tall storage the right multiplier is Q.T, so reverse the two
    # separately rounded symmetric factors.
    left, right = (s, w) if down else (w, s)
    run(
        SymGram(
            width=256,
            dense=True,
            stages=pair.dense_stages,
            single_barrier=pair.dense_overlap,
            pair_stage="q",
            fit=pair.fit,
            mirror=pair.mirror,
            upper=down and pair.mirror,
        ),
        left,
        q,
        right,
        g,
    )
    lhs, rhs = (x, q) if down else (q, x)
    publish = schedule.publish_unroll
    final = BF16Apply(
        down,
        2 if publish else schedule.columns,
        schedule.publish_stages if publish else schedule.apply_stages,
        publish,
        schedule.min_blocks,
        single_barrier=bool(schedule.overlap_apply),
        pair_mode="apply",
    )
    if publish:
        launch(
            final,
            n,
            1,
            lhs.view(torch.int32),
            rhs.view(torch.int32),
            master,
            model,
            peaks,
            rates,
        )
    else:
        # The final MMA emits BF16 bits even when scratch was allocated
        # as FP16 by a standalone caller. The split publisher reads BF16.
        result = scratch.view(torch.bfloat16)
        run(final, lhs, rhs, result)
        launch(FullPublish(), master.numel(), 1, master, result, model, peaks, rates)


def update(
    schedule,
    down,
    master,
    model,
    momentum,
    grad,
    clip,
    peaks,
    rates,
    *,
    workspace=None,
    pair=None,
):
    """Caller checks physical storage, alignment and peak layout before capture."""
    x, g, z, dst = _workspace(grad, down) if workspace is None else workspace
    prepare_direction(schedule, momentum, grad, clip, x)
    _solve(schedule, down, master, model, peaks, rates, pair, x, g, z, dst)


def split_banks(schedules, banks, momentum, clip, rates, worker, chunk):
    """Overlap the complete next lookahead with a 60-matrix five-step solve."""
    main = torch.cuda.current_stream(clip.device)
    if not schedules[False].norm_parts:
        # ATen may select a different reduction tree for a smaller batch.
        raise ValueError("Splitting gate/up requires fixed norm partitions")
    if not banks or len(banks) != len(momentum) or worker == main or chunk < 1:
        raise ValueError("Expected independent banks, positive chunk and side stream")
    groups = []
    for i, ((p, w, peak), m) in enumerate(zip(banks, momentum, strict=True)):
        down = bool(i % 2)
        shape = (1, 60, 768, 256) if down else (2, 60, 256, 768)
        # Keep consecutive gate/up pairs together. No packing or transpose.
        tensors = [t.view(shape) for t in (p, w, m, p.grad)]
        for parts in zip(*tensors, peak.view(shape[0], -1), strict=True):
            groups.append((down, *parts))

    x, g, z, dst = _workspace(banks[0][0], True)
    slots = (x, torch.empty_like(x))

    def prepare(i):
        down, p, _, m, grad, _ = groups[i]
        schedule = schedules[down]
        out = slots[i % 2].view_as(p)
        partial = _momentum(
            m, grad, clip, out, schedule.norm_parts, chunk if i else len(out)
        )
        _normalize(schedule, out, partial)

    prepare(0)
    for i, (down, p, w, _, _, peak) in enumerate(groups):
        if i:
            main.wait_stream(worker)
        if i + 1 < len(groups):
            # The previous solve released the other slot. Only main uses g,z,dst.
            worker.wait_stream(main)
            with torch.cuda.stream(worker):
                prepare(i + 1)
        _solve(
            schedules[down],
            down,
            w,
            p,
            peak,
            rates,
            None,
            slots[i % 2].view_as(p),
            g,
            z,
            dst.view_as(p),
        )


def overlap_banks(
    schedules,
    banks,
    momentum,
    clip,
    rates,
    pair,
    worker,
    chunk,
    *,
    iterations=5,
    feedback=None,
    capture=None,
):
    """Alternate gate/up and down. Only the next bank's EMA runs on worker."""
    main = torch.cuda.current_stream(clip.device)
    if not banks or len(banks) != len(momentum) or chunk < 1 or worker == main:
        raise ValueError(
            "Expected independent banks, a positive chunk and a side stream"
        )
    x, g, z, dst = _workspace(banks[0][0], False)
    # Distinct lookaheads survive until publication. The square temporaries
    # and destination are only ever touched by the serial solves.
    work = (
        (x, g, z, dst),
        (x.new_empty(60, 768, 256), g[:60], z[:60], dst[:60].view(60, 768, 256)),
    )

    def start(i, count):
        down = bool(i % 2)
        return _momentum(
            momentum[i],
            banks[i][0].grad,
            clip,
            work[down][0],
            schedules[down].norm_parts,
            count,
        )

    partial = start(0, len(x))
    for i, (model, master, peaks) in enumerate(banks):
        down = bool(i % 2)
        schedule = schedules[down]
        if i:
            main.wait_stream(worker)
        _normalize(schedule, work[down][0], partial)
        if i + 1 < len(banks):
            # The preceding solve has released this slot. The following
            # join also covers partial sums before their storage is reused.
            worker.wait_stream(main)
            with torch.cuda.stream(worker):
                partial = start(i + 1, chunk)
        if capture is not None:
            capture[i].copy_(work[down][0])
        action = feedback(i) if feedback is not None else None
        _solve(
            schedule,
            down,
            master,
            model,
            peaks,
            rates,
            pair,
            *work[down],
            iterations=iterations,
            action=action,
        )


def _solve(
    schedule,
    down,
    master,
    model,
    peaks,
    rates,
    pair,
    x,
    g,
    z,
    dst,
    *,
    iterations=5,
    action=None,
):
    gram = SymGram(
        tall=down,
        stages=schedule.gram_stages,
        warps=schedule.gram_warps,
        bf16=True,
        k_step=schedule.gram_k,
    )
    poly = SymGram(
        width=256,
        poly=True,
        bf16=True,
        stages=schedule.poly_stages,
        single_barrier=bool(schedule.overlap_poly),
    )
    apply = BF16Apply(
        down,
        schedule.columns,
        schedule.apply_stages,
        min_blocks=schedule.min_blocks,
        single_barrier=bool(schedule.overlap_apply),
    )
    if action is not None:
        from rtx.kernels.expert_muon import DelayedPublish

        group, sample, settle, pending = action
        if pair is not None or iterations not in (3, 4):
            raise ValueError("Delayed correction requires a short direct prefix")
    count = 5 if action is not None and sample else iterations
    cheap = None
    for i in range(count):
        if i == 3 and pair is not None:
            return paired_tail(
                pair, schedule, down, x, g, z, dst, master, model, peaks, rates
            )
        launch(gram, len(x), 1, x.view(torch.int32), g.view(torch.int32))
        launch(poly, len(x), 1, g.view(torch.int32), z.view(torch.int32))
        lhs, rhs = (x, z) if down else (z, x)
        a, b = lhs.view(torch.int32), rhs.view(torch.int32)
        if action is None and i == iterations - 1 and schedule.publish_unroll:
            final = BF16Apply(
                down,
                2,
                schedule.publish_stages,
                schedule.publish_unroll,
                schedule.min_blocks,
                single_barrier=bool(schedule.overlap_apply),
            )
            launch(final, len(x), 1, a, b, master, model, peaks, rates)
            return
        if i == 2 and pair is not None:
            # The BF16 rounding of step three occurs before this cast.
            apply = replace(apply, pair_mode="cast")
        launch(apply, len(x), 1, a, b, dst.view(torch.int32))
        x, dst = dst, x
        if action is not None and i == iterations - 1:
            # Preserve the cheap direction only when a fifth step would
            # overwrite step three in the ping-pong workspace.
            cheap = x
        if cheap is not None and dst is cheap and i + 1 < count:
            dst = torch.empty_like(x)
    if action is not None:
        launch(
            DelayedPublish(group, sample, settle),
            master.numel(),
            1,
            master,
            cheap,
            x,
            model,
            peaks,
            rates,
            pending,
        )
        return
    launch(FullPublish(), master.numel(), 1, master, x, model, peaks, rates)


def _fixture(device, down):
    # No live parameters, gradients, optimizer history or global RNG touched.
    rng = torch.Generator(device=device).manual_seed(841)
    shape = (60, 768, 256) if down else (120, 256, 768)
    w = torch.randn(shape, generator=rng, device=device) * 0.02
    m = torch.randn(shape, generator=rng, device=device) * 0.001
    g = torch.randn(shape, generator=rng, device=device, dtype=torch.bfloat16) * 0.003
    g[0].zero_()
    m[0].zero_()
    master, model, momentum = (
        torch.empty_like(w),
        torch.empty_like(g),
        torch.empty_like(m),
    )
    peaks = g.new_empty(g.numel() // 128)
    args = (
        master,
        model,
        momentum,
        g,
        w.new_tensor(0.73),
        peaks,
        w.new_tensor([0.999965, -0.00194]),
    )

    def reset():
        master.copy_(w)
        momentum.copy_(m)

    return args, reset, (master, model, momentum, peaks)


@torch.no_grad()
def select(device, down, *, root=None, refresh=False):
    device = torch.device(device)
    if (
        torch.cuda.is_current_stream_capturing()
        or torch.cuda.current_stream() == torch.cuda.default_stream()
    ):
        raise ValueError(
            "Select full Muon before graph capture on a non-default stream"
        )
    if device != torch.device(
        "cuda", torch.cuda.current_device()
    ) or torch.cuda.get_device_capability(device) != (12, 0):
        raise ValueError("Select on the active SM120 device")
    options = candidates(down, norm_partitions(device, down))
    key = runtime_winner_key(
        "sparse_muon_bf16",
        MXFP8Problem(60 if down else 120, 256, 768),
        device=device,
        variant="down" if down else "gate_up",
        kernel_revision=REVISION,
    )
    if not refresh:
        hit = load_runtime_winner(
            key,
            Schedule.from_cache,
            root=root,
            rejection=lambda c: None if c in options else "Invalid schedule",
        )
        if hit is not None:
            return hit, {"cached": True, "winner": asdict(hit)}
    args, reset, outputs = _fixture(device, down)
    graphs = {}
    rejected = []
    # Replays alternate order. Share only explicit buffers overwritten on
    # every call. Each graph owns its remaining temporary allocations.
    workspace = _workspace(args[3], down)
    for i, config in enumerate(options):
        reset()
        update(config, down, *args, workspace=workspace)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            update(config, down, *args, workspace=workspace)
        reset()
        outputs[1].fill_(float("nan"))
        outputs[3].fill_(float("nan"))
        graph.replay()
        if i == 0:
            ref = [x.clone() for x in outputs]
        elif not all(torch.equal(x, y) for x, y in zip(outputs, ref, strict=True)):
            rejected.append(i)
            continue
        graphs[i] = graph

    def measure(ids, rounds):
        samples = {i: [] for i in ids}
        for j in range(rounds + 2):
            for i in ids if j % 2 else reversed(ids):
                reset()
                a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                a.record()
                graphs[i].replay()
                b.record()
                if j >= 2:
                    samples[i].append((a, b))
        torch.cuda.current_stream().synchronize()
        return {
            i: statistics.median(a.elapsed_time(b) for a, b in ts)
            for i, ts in samples.items()
        }

    times = measure(list(graphs), 8)
    finalists = list(dict.fromkeys([0, *sorted(times, key=times.get)[:3]]))
    confirmed = measure(finalists, 16)
    index = min(confirmed, key=confirmed.get)
    if confirmed[index] >= 0.99 * confirmed[0]:
        index = 0
    winner = options[index]
    info = {
        "cached": False,
        "candidates": [asdict(c) for c in options],
        "rejected": rejected,
        "screen_ms": times,
        "confirmed_ms": confirmed,
        "winner": asdict(winner),
    }
    save_runtime_winner(
        key,
        asdict(winner),
        config_id=stable_id(asdict(winner)),
        root=root,
        median_ms=confirmed[index],
        metadata=info,
    )
    return winner, info
