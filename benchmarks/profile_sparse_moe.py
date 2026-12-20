"""Trained sparse encoder step and fourth-block frozen expert profiling."""

import argparse
import json
import statistics
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import rtx
from benchmarks.cute49_trials import observe
from benchmarks.train_byte_attention import examples, step_policy
from benchmarks.train_moe_convergence import Trainer
from benchmarks.train_moe_precision import windows
from benchmarks.train_sparse_mlm import (
    LENGTH,
    MASK,
    TOKENS,
    D,
    E,
    Encoder,
    H,
    mx_config,
)
from rtx.routing import BalancedRouting

FORMATS = ("mxfp8", "nvfp4")


def configure(router, shards, groups=4, threads=128):
    from dataclasses import replace

    f = replace(router.config.forward, threads=threads, column_groups=groups)
    router.config = replace(
        router.config,
        forward=f,
        backward=f,
        flat_column_shards_forward=shards,
        flat_column_shards_backward=shards,
    )
    router.sinkhorn_config = f
    router._refresh_selection_spec()


def load(args, count=1, *, expected_arm="swiglu"):
    state = torch.load(
        args.checkpoint, map_location="cpu", mmap=True, weights_only=True
    )
    cfg = state["config"]
    data = np.load(args.corpus, mmap_mode="r")
    offsets, _ = windows(data, cfg["steps"], 32, cfg["seed"], tokens=TOKENS)
    import hashlib

    digest = hashlib.sha256(np.asarray(offsets, dtype=np.int64).tobytes()).hexdigest()
    if digest != cfg["data_offsets"] or cfg["arm"] != expected_arm:
        raise ValueError(f"Expected the sparse {expected_arm} training recipe")
    batches = []
    for step, start in enumerate(offsets[-count:], cfg["steps"] - count + 1):
        _, rate = step_policy(step, cfg["steps"], cfg["peak_lr"])
        ids, y, pos, cu = examples(
            data[start : start + TOKENS],
            LENGTH,
            mlm=True,
            seed=cfg["seed"] + step,
            rate=rate,
        )
        batches.append((ids, y, pos, cu[: 1 + TOKENS // LENGTH]))
    return state["model"], batches[0] if count == 1 else batches


def compare_grads(args):
    state, batches = load(args, 16)
    arms = {}
    for fmt in ("nvfp4", "nvfp4_adjoint", "nvfp4_wide"):
        tr = Trainer(compiled(build(state, fmt)))
        tr.capture(batches[-1])
        arms[fmt] = tr
    report = []
    for batch in batches:
        ref = arms["nvfp4"]
        loss = ref.replay(batch)[0].item()
        grads = [p.grad.clone() for p in ref.master]
        norm = sum(g.square().sum() for g in grads).sqrt()
        row = {"loss": loss, "norm": norm.item()}
        for fmt, tr in arms.items():
            val = tr.replay(batch)[0].item()
            diff = sum(
                (p.grad - q).square().sum()
                for p, q in zip(tr.master, grads, strict=True)
            )
            row[fmt] = {
                "delta_loss": val - loss,
                "relative_grad": float(diff.sqrt() / norm),
            }
        print(row)
        report.append(row)
    args.output.write_text(json.dumps(report, allow_nan=False))


def build(state, fmt, *, attention="bf16"):
    model = Encoder("silu", fmt.split("_")[0], attention=attention)
    if fmt.endswith("_wide"):
        for b in model.blocks:
            configure(b.router, 64, 4, 256)
    if fmt.endswith("_adjoint"):
        from dataclasses import replace

        for b in model.blocks:
            r = b.router
            r.config = replace(
                r.config,
                backward=replace(r.config.backward, threads=256),
                flat_column_shards_backward=64,
            )
            r._refresh_selection_spec()
    model.load_state_dict(state)
    return model.cuda()


def fixture(state, batch, path):
    model = build(state, "nvfp4")
    x = model.embed(batch[0].cuda()).bfloat16()
    for i, b in enumerate(model.blocks):
        if i == 3:
            skip = b.attention(x, model.sin, model.cos)
            z = b.mid(skip.float()).bfloat16()
            route = b.router(z)
            gu, down = b.gu.view(E, 2 * H, D), b.down.view(E, D, H)
            y = rtx.nvfp4_routed_experts(z, gu, down, route)
            x = skip + y.bfloat16()
        else:
            x = b(x, model.sin, model.cos)
    logits = F.linear(
        model.norm(x.float()).bfloat16(), model.embed.weight[:MASK].bfloat16()
    ).float()
    loss = F.cross_entropy(logits, batch[1].cuda())
    (dy,) = torch.autograd.grad(loss, y)
    values = [t.detach().cpu() for t in (z, gu, down, *route, dy)]
    torch.save(values, path)
    print("fixture loss", loss.item(), dy.float().norm().item())


def compiled(fn):
    return torch.compile(
        fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )


def full(state, batch, fmt, checks, reference):
    tr = Trainer(compiled(build(state, fmt)))
    tr.capture(batch)
    tr.prepare_update()
    tr.reset_optimizer()
    train, _, (loss, _) = next(iter(tr.graphs.values()))

    def step():
        train.replay()
        tr.update_graph.replay()

    for _ in range(3):
        step()
    assert torch.isfinite(loss + tr.norm) and tr.lr.item() == 0
    check = checks[fmt] = {"loss": loss.item(), "grad_norm": tr.norm.item()}
    if not reference:
        reference.extend(p.grad.clone() for p in tr.master)
    else:
        error = sum(
            (p.grad - q).square().sum()
            for p, q in zip(tr.master, reference, strict=True)
        )
        check["relative_grad_vs_first"] = float(
            error.sqrt() / sum(t.square().sum() for t in reference).sqrt()
        )
    if len(checks) == 1:
        train.replay()
        error = sum(
            (p.grad - q).square().sum()
            for p, q in zip(tr.master, reference, strict=True)
        )
        check["repeat_relative_grad"] = float(
            error.sqrt() / sum(t.square().sum() for t in reference).sqrt()
        )
    print(fmt, check)
    return {"step": step, "model": train.replay, "update": tr.update_graph.replay}


def expert(path, fmt, checks, reference):
    z, gu, down, ids, w, inv, dy = torch.load(
        path, map_location="cuda", weights_only=True
    )
    if fmt == "nvfp4_scales":
        # Diagnostic upper bound. These weights are immutable throughout the replay.
        from unittest.mock import patch

        from rtx.fp4 import _outer_tensor_scale

        saved = {tuple(t.shape): _outer_tensor_scale(t, "power2") for t in (gu, down)}

        def with_weight_scales(tensor, mode):
            if tuple(tensor.shape) in saved:
                assert mode == "power2"
                return saved[tuple(tensor.shape)]
            return _outer_tensor_scale(tensor, mode)

        with patch("rtx.fp4._outer_tensor_scale", with_weight_scales):
            return capture_expert(z, gu, down, ids, w, inv, dy, fmt, checks, reference)
    return capture_expert(z, gu, down, ids, w, inv, dy, fmt, checks, reference)


def capture_expert(z, gu, down, ids, w, inv, dy, fmt, checks, reference):
    leaves = (z, gu, down, w)
    for t in leaves:
        t.requires_grad_()
    cfg = mx_config()

    def run(x, g, d, weights):
        r = BalancedRouting(ids, weights, inv)
        if fmt.startswith("nvfp4"):
            return rtx.nvfp4_routed_experts(x, g, d, r)
        return rtx.mxfp8_routed_experts(x, g, d, r, config=cfg)

    f = compiled(run)

    def train():
        y = f(*leaves)
        return (y, *torch.autograd.grad(y, leaves, dy))

    for _ in range(3):
        expected = train()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        results = train()
    g.replay()
    for a, b in zip(results, expected, strict=True):
        torch.testing.assert_close(a, b)
        assert a.isfinite().all()
    with torch.no_grad():
        for _ in range(3):
            f(*leaves)
        fg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(fg, stream=torch.cuda.current_stream()):
            out = f(*leaves)
        fg.replay()
        assert out.isfinite().all()
    if not reference:
        reference.extend((*results, out))
    elif fmt == "nvfp4_scales":
        checks[fmt] = [
            torch.equal(a, b) for a, b in zip(reference, (*results, out), strict=True)
        ]
        print("identical", checks[fmt])
        assert all(checks[fmt])

    def replay():
        # Keep graph inputs and returned tensors alive across replays.
        _ = (leaves, results, out, dy, ids, inv)
        g.replay()

    return {"train": replay, "inference": fg.replay, "uncaptured": train}


def sample(fn, reps):
    for _ in range(3):
        fn()
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    a.record()
    for _ in range(reps):
        fn()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) / reps


def measure(a, b, *, metadata, repeats):
    """Use the same four paired groups without requiring local profiling tools."""
    import time

    from benchmarks.bench_saved_activations import ORDERS

    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    arms = {"A": a, "B": b}

    def run(key):
        start.record()
        for _ in range(repeats):
            arms[key]()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) / repeats

    for key in "AB" * 5:
        run(key)
    groups = []
    for i, order in enumerate(ORDERS):
        if i:
            time.sleep(4)
        group = {"A": [], "B": [], "order": order, "before": observe()}
        for key in order:
            group[key].append(run(key))
        group["after"] = observe()
        groups.append(group)
    ratios = [statistics.median(g["B"]) / statistics.median(g["A"]) for g in groups]
    medians = {
        key: statistics.median(x for g in groups for x in g[key]) for key in arms
    }
    return {
        "groups": groups,
        "metadata": metadata,
        "clock": "cuda",
        "gap_s": 4,
        "warmup": 5,
        "repeats": repeats,
        "summary": {
            "median_ms": medians,
            "group_b_over_a": ratios,
            "speedup_a_over_b": 1 / statistics.median(ratios),
        },
    }


def main(args):
    if args.mode == "check":
        return compare_grads(args)
    result = {
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(),
        "scope": args.scope,
        "mode": args.mode,
    }
    if args.scope == "full" or not args.fixture.exists():
        state, batch = load(args)
        if args.scope == "expert":
            fixture(state, batch, args.fixture)
    runs = {}
    memory = {}
    checks = result["checks"] = {}
    reference = []
    for fmt in args.formats:
        torch.cuda.synchronize()
        start = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        runs[fmt] = (
            full(state, batch, fmt, checks, reference)
            if args.scope == "full"
            else expert(args.fixture, fmt, checks, reference)
        )
        torch.cuda.synchronize()
        memory[fmt] = {
            "peak_extra": torch.cuda.max_memory_allocated() - start,
            "live_extra": torch.cuda.memory_allocated() - start,
        }
    result["memory"] = memory
    if args.mode == "time":
        a, b = runs.values()
        live = torch.cuda.memory_allocated()
        for phase in a:
            if phase == "uncaptured":
                continue
            reps = 2 if args.scope == "full" else 12
            if phase in ("train", "step", "inference"):
                report = measure(
                    a[phase],
                    b[phase],
                    metadata={
                        "formats": args.formats,
                        "scope": args.scope,
                        "phase": phase,
                    },
                    repeats=reps,
                )
                result[phase] = report
                print(phase, report["summary"])
            else:
                result[phase] = {
                    k: [sample(v[phase], reps) for _ in range(9)]
                    for k, v in runs.items()
                }
                print(
                    phase, {k: statistics.median(t) for k, t in result[phase].items()}
                )
        result["live_growth"] = torch.cuda.memory_allocated() - live
        args.output.write_text(json.dumps(result, indent=2))
    else:
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for fmt, fns in runs.items():
            if args.mode == "counters":
                fns["uncaptured"]()
            else:
                for phase in (
                    ("model", "update")
                    if args.scope == "full"
                    else ("train", "inference")
                ):
                    with torch.cuda.nvtx.range(fmt + "_" + phase):
                        for _ in range(3):
                            fns[phase]()
                        torch.cuda.synchronize()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scope", choices=["full", "expert"])
    p.add_argument("mode", choices=["time", "trace", "counters", "check"])
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--fixture", type=Path)
    p.add_argument(
        "--corpus", type=Path, default=Path("training_data/byte150/fineweb.npy")
    )
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--formats",
        choices=(
            *FORMATS,
            "bf16",
            "mxfp8_wide",
            "nvfp4_wide",
            "nvfp4_scales",
            "nvfp4_adjoint",
        ),
        nargs="+",
        default=FORMATS,
    )
    args = p.parse_args()
    if args.scope == "expert" and not args.fixture:
        p.error("Expert mode requires --fixture")
    if (args.scope == "full" or not args.fixture.exists()) and not args.checkpoint:
        p.error("Provide --checkpoint to load trained weights")
    if args.mode in ("time", "check") and not args.output:
        p.error("Provide --output for measurements")
    if args.mode == "time" and len(set(args.formats)) != 2:
        p.error("Timing requires two distinct formats")
    if len(set(args.formats)) != len(args.formats):
        p.error("Repeated format")
    if args.mode == "check" and args.scope != "full":
        p.error("Check compares full-model routers")
    if args.mode == "counters" and args.scope != "expert":
        p.error("Counters require expert scope")
    if "nvfp4_scales" in args.formats and (
        args.scope != "expert" or args.formats != ["nvfp4", "nvfp4_scales"]
    ):
        p.error("Compare expert nvfp4 against nvfp4_scales")
    if args.scope == "expert" and any(
        f == "bf16" or f.endswith(("_adjoint", "_wide")) for f in args.formats
    ):
        p.error("BF16 and router comparisons require full scope")
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        torch._dynamo.config.patch(recompile_limit=24),
    ):
        main(args)
