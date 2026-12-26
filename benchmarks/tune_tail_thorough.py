"""Bounded two-round search for the measured fullgraph training path."""

import argparse
import gc
import json
import time
from hashlib import sha256
from pathlib import Path
from statistics import median

import torch

from rtx.autotune.effort import AutotunePolicy

from . import profile_tail_situ_norm as study
from . import tail_thorough as space

perf = study.perf
POLICY = AutotunePolicy.preset("thorough", allow_bf16_dw=False)
ROLES = (("shared", "rope"), *((m, r) for r in space.ROLES for m in ("nv", "mx")))


def source():
    return sha256(
        Path(__file__).read_bytes()
        + Path(space.__file__).read_bytes()
        + study.source().encode()
        + perf.source().encode()
    ).hexdigest()


def inputs(mode, role, m, k, h, seed):
    torch.manual_seed(seed)

    def rand(*shape, scale=1.0, bias=0.0):
        return (torch.randn(shape, device="cuda") * scale + bias).bfloat16()

    w = rand(k, scale=0.1, bias=1)
    x = rand(m, k, scale=0.4)
    if role == "rope":
        angles = torch.rand(512, 32, device="cuda") * 6.28
        args = (rand(m // 512, 512, k * 3, scale=0.4), rand(2, 64, scale=0.1, bias=1))
        extra = (angles.cos(), angles.sin())
        dy = tuple(rand(m // 512, 512, k // 64, 64, scale=0.01) for _ in range(3))
    else:
        extra = ()
        if role == "qkv":
            args = x, w, rand(3 * k, k, scale=0.02)
        elif role == "out":
            args = x, rand(k, k, scale=0.005)
        else:
            args = x, w, rand(2 * h, k, scale=0.02), rand(k, h, scale=0.005)
        dy = (rand(m, k * 3 if role == "qkv" else k, scale=0.01),)
    return tuple(t.requires_grad_() for t in args), extra, dy


def build(mode, role, p, ref, data):
    args, extra, dy = data
    if role == "rope":

        def fn():
            return space.rope.Pair.apply(*args, *extra, p["backward"])
    elif role == "qkv":
        spec = space.spec(p, mode, role)

        def fn():
            return (space.dw.project(*args, spec),)
    elif role == "situ":
        plan = (
            p["tile"] if mode == "mx" else space.nv_plan(p, study.selected(ref, "nv"))
        )

        def fn():
            return (space.situ.project(*args, plan),)
    elif mode == "nv":
        f, dx, dw, order = space.spec(p, mode, role)

        def fn():
            return (
                space.layers.direct_projection(
                    *args, fwd=f, dx=dx, dw=dw, parallel=order
                ),
            )
    else:
        f, b = space.mx_linear(p, args[0].shape[0], *args[1].shape)

        def fn():
            return (
                space.pre.fp8.mxfp8_linear(
                    *args, autotune=False, dynamic_config=f, backward_config=b
                ),
            )

    def call():
        y = fn()
        grads = torch.autograd.grad(y, args, dy)
        return *(a.detach() for a in y), *grads

    plans = {"rope": p} if role == "rope" else {mode: {role: p}}
    with space.dispatch(plans):
        for _ in range(2):
            call()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            outputs = call()
    return graph, outputs


def replay(arm, seed):
    torch.cuda.manual_seed(seed)
    arm[0].replay()
    return arm[1], torch.cuda.get_rng_state()


def errors(ref, out):
    vals, rng = ref
    if not rng.equal(out[1]):
        raise ValueError("RNG mismatch")
    return [
        float((b.float() - a.float()).norm() / a.float().norm().clamp_min(1e-15))
        for a, b in zip(vals, out[0], strict=True)
    ]


def timed(arms, order, replays):
    events = []
    for i in order:
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        arms[i][0].replay()
        start.record()
        for _ in range(replays):
            arms[i][0].replay()
        end.record()
        events.append((i, start, end))
    events[-1][-1].synchronize()
    return [[idx, a.elapsed_time(b) / replays] for idx, a, b in events]


def tune(ref, mode, role):
    began = time.monotonic()
    cfg = ref["setup"]
    m, k, h = cfg["batch"] * 512, cfg["layout"]["width"], cfg["layout"]["hidden"]
    data = inputs(mode, role, m, k, h, 873)
    anchor = space.base(ref, mode, role)
    original = build(mode, role, anchor, ref, data)
    rows = []
    calls = 4 if m >= 16384 else 12

    def screen(p):
        t = time.monotonic()
        row = {"plan": p}
        try:
            arm = original if p == anchor else build(mode, role, p, ref, data)
            # Replays overwrite the graph outputs, including the reference.
            diff = errors(replay(original, 811), replay(arm, 811))
            row["errors"] = diff
            if not all(v <= 0.005 for v in diff):
                raise ValueError("Gradient or output mismatch")
            samples = timed([original, arm], [0, 1, 1, 0, 1, 0, 0, 1], calls)
            row["samples"] = samples
            row["ratio"] = median(t for i, t in samples if i == 0) / median(
                t for i, t in samples if i == 1
            )
        except (ValueError, RuntimeError) as e:
            if (
                p == anchor
                or "CUDA error" in str(e)
                or "illegal memory" in str(e)
                or "out of memory" in str(e)
            ):
                raise
            row["reject"] = str(e)[:240]
        row["elapsed"] = time.monotonic() - t
        rows.append(row)
        print(
            "TRIAL",
            mode,
            role,
            len(rows),
            round(row.get("ratio", 0), 4),
            row.get("reject", ""),
            flush=True,
        )

    def rank():
        return sorted(
            (i for i, r in enumerate(rows) if "ratio" in r and i),
            key=lambda i: -rows[i]["ratio"],
        )

    for plan in space.propose(anchor, mode, role, 24):
        screen(plan)
    if role != "rope":
        for plan in space.propose(
            anchor,
            mode,
            role,
            POLICY.max_trials - len(rows),
            [row["plan"] for row in rows],
            [rows[i]["plan"] for i in rank()[:4]],
        ):
            screen(plan)
    ids = [0, *rank()[:3]]
    arms = [original] + [build(mode, role, rows[i]["plan"], ref, data) for i in ids[1:]]
    changed = inputs(mode, role, m, k, h, 875)
    with torch.no_grad():
        for group, replacement in zip(data, changed, strict=True):
            for a, b in zip(group, replacement, strict=True):
                a.copy_(b)
    del changed
    check = replay(original, 817)
    for i, arm in zip(ids, arms, strict=True):
        diff = errors(check, replay(arm, 817))
        rows[i]["fresh_errors"] = diff
    order = list(range(len(ids)))
    rounds = []
    for j in range(8):
        permutation = order[j % len(ids) :] + order[: j % len(ids)]
        rounds.append(timed(arms, permutation + permutation[::-1], calls * 2))
    choice = 0
    best = 1.0
    for j, i in enumerate(ids):
        ratios = []
        for group in rounds:
            ratios.append(
                median(t for v, t in group if v == 0)
                / median(t for v, t in group if v == j)
            )
        rows[i]["confirmed"] = ratios
        gain = median(ratios)
        if (
            gain > max(best, 1.005)
            and sum(v > 1 for v in ratios) >= 6
            and all(e <= 0.005 for e in rows[i]["fresh_errors"])
        ):
            choice, best = i, gain
    print(
        "SELECT", mode, role, choice, round(best, 5), rows[choice]["plan"], flush=True
    )
    return {
        "rows": rows,
        "calls": calls,
        "finalists": ids,
        "confirmation": rounds,
        "choice": choice,
        "elapsed": time.monotonic() - began,
    }


def run(reference, dest):
    ref = study.full.report.read(reference)
    if ref["board"] != perf.job.board():
        raise ValueError("Changed board")
    dest.mkdir(parents=True, exist_ok=True)
    for mode, role in ROLES:
        path = dest / f"{mode}-{role}.json"
        identity = {
            "source": source(),
            "reference": sha256(reference.read_bytes()).hexdigest(),
            "board": ref["board"],
            "torch": str(torch.__version__),
            "mode": mode,
            "role": role,
        }
        if path.exists():
            if json.loads(path.read_text())["identity"] != identity:
                raise ValueError("Stale trial record")
            continue
        result = tune(ref, mode, role)
        result["identity"] = identity
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(result, allow_nan=False))
        temp.replace(path)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    perf.batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), perf.batch.mixed.experiment():
        run(args.reference, args.dest)
