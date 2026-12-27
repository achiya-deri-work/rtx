"""Matched optimizer graph replay on the masked 1B encoder and existing 1B inputs."""

import argparse
import math
import time
from pathlib import Path

import torch

from .packed_recovery import measure
from .train_packed_1b import capture_training, setup, write


def buffers(opt):
    for state in opt.state.values():
        yield from (v for v in state.values() if torch.is_tensor(v))
    for group in opt.param_groups[1:]:
        yield from (p.detach() for p in group["params"])
    for unit in opt._units:
        if not getattr(unit, "delayed", False):
            yield from (x for x in unit.data if torch.is_tensor(x))
    if opt._delayed:
        group = opt._delayed
        yield from (w.payload for _, w in group.writers)
        yield from (group.peaks, group.outer, group.flags)


def compare_clipping(opt, compiled, train, apply, metadata):
    """Keep weights fixed and compare both full backwards including global norm."""
    from rtx.optim._grad_norm import _partials, global_norm

    opt.release_graph_()
    units = [u for u in opt._units if getattr(u, "norm", None)]
    params = [p for g in opt.param_groups for p in g["params"] if p.grad is not None]
    reused = sum(
        _partials(p.grad, leaf) is not None for p, leaf in opt._norm_leaves.items()
    )
    if not reused:
        return {"reused": 0}
    rng = torch.cuda.get_rng_state()
    tuned = [p.grad for p in params]
    leaves = [(leaf, leaf.grad) for leaf in opt._norm_leaves.values()]
    for u in units:
        u.norm = None
    plain = capture_training(opt, compiled, train)
    ordinary = [p.grad for p in params]

    def prepare(key):
        for p, grad in zip(params, tuned if key == "B" else ordinary, strict=True):
            p.grad = grad
        torch.cuda.set_rng_state(rng)
        torch.cuda.synchronize()

    def run(call):
        metrics = call(train, 5)
        norm = opt._global_norm(params)
        torch.cuda.synchronize()
        return metrics, norm

    # capture_training clears the leaf gradients. Restore each original
    # binding to its captured buffer before replaying the tuned graph.
    for leaf, grad in leaves:
        leaf.grad = grad
    prepare("A")
    a, ref = run(plain)
    prepare("B")
    b, norm = run(apply)
    assert torch.equal(a, b)
    # The encoder backward can differ even on repeated replays of one
    # graph. Compare reductions on exactly the same gradients, per bank
    # and globally. The GEMM tuner separately checks bitwise dW equality
    # on matched operands before admitting the schedule.
    changed = sum(not torch.equal(x, y) for x, y in zip(ordinary, tuned, strict=True))
    errors = []
    for p, leaf in opt._norm_leaves.items():
        tail = _partials(p.grad, leaf)
        if tail is not None:
            expected = torch.linalg.vector_norm(p.grad, dtype=torch.float32)
            actual = tail.sum().sqrt()
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=0)
            errors.append((actual - expected).abs() / expected.clamp_min(1e-30))
    assert len(errors) == reused
    identical = global_norm(params, {})
    torch.testing.assert_close(identical, norm, rtol=1e-6, atol=0)
    result = measure(
        lambda: run(plain),
        lambda: run(apply),
        metadata={**metadata, "serial": "torch norm", "tuned": "auto norm"},
        stage=prepare,
        gap=4,
    )
    result.update(
        reused=reused,
        gradients=len(params),
        torch_norm=identical.item(),
        separate_replay_norm=ref.item(),
        separate_replay_changed=changed,
        worst_bank_relative_error=torch.stack(errors).max().item(),
        fused_norm=norm.item(),
    )
    print("forward, backward and clipping", result["summary"], flush=True)
    return result


def benchmark(work, out, arm, steps, compare_norm=False):
    out.mkdir(parents=True)
    start = time.monotonic()
    _model, opt, train, _val, _tables, apply, _compiled = setup(work, arm, out)
    setup_seconds = time.monotonic() - start
    write(out / "muon.json", opt.muon_results)
    for i in range(5):
        apply(train, i)
        opt.step(max_grad_norm=1.0)
        if i == 0:
            opt.capture_step_()

    # Use the same parameter objects, warm state, forward/backward and Gram
    # plans. Only the expert schedule and square solve differ between graphs.
    group = opt._delayed or opt._mx_schedule
    graphs = {"B": opt._capture}
    square = opt._square_plans
    if group:
        plan = group.schedule
        group.schedule = None
    opt._square_plans = {}
    opt.capture_step_()
    graphs["A"] = opt._capture
    opt._square_plans = square
    if group:
        group.schedule = plan

    state = [t.detach() for t in buffers(opt)]
    backup = [t.clone() for t in state]
    rng = torch.cuda.get_rng_state()

    def prepare(key):
        opt._capture = graphs[key]
        for x, y in zip(state, backup, strict=True):
            x.copy_(y)
        torch.cuda.set_rng_state(rng)
        torch.cuda.synchronize()

    def update():
        opt.step(max_grad_norm=1.0)
        torch.cuda.synchronize()

    def step():
        metrics = apply(train, 5)
        opt.step(max_grad_norm=1.0)
        metrics.tolist()
        torch.cuda.synchronize()

    prepare("A")
    update()
    reference = [x.to("cpu", copy=True) for x in state]
    prepare("B")
    update()
    for i, (x, y) in enumerate(zip(state, reference, strict=True)):
        if not torch.equal(
            x.reshape(-1).view(torch.uint8).cpu(), y.reshape(-1).view(torch.uint8)
        ):
            raise AssertionError(f"Changed optimizer or published buffer {i}")
    del reference
    metadata = {
        "arm": arm,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "buffers": len(state),
        "setup_seconds": setup_seconds,
        "serial": "A",
        "tuned": "B",
    }
    result = {}
    for scope, callback in (("step", step), ("optimizer", update)):
        result[scope] = measure(
            callback, callback, metadata=metadata, gap=4, stage=prepare
        )
        print(scope, result[scope]["summary"], flush=True)
    prepare("B")
    start = time.perf_counter()
    for i in range(6, 6 + steps):
        metrics = apply(train, i)
        opt.step(max_grad_norm=1.0)
        row = [*metrics.tolist(), opt.last_grad_norm.item()]
        if not all(map(math.isfinite, row)):
            raise FloatingPointError(f"Nonfinite metrics at index {i}")
    torch.cuda.synchronize()
    result["continuation"] = {
        "steps": steps,
        "ms": (time.perf_counter() - start) * 1000 / steps,
        "last": row,
        "repairs": getattr(opt, "expert_repairs", 0),
    }
    write(out / "paired.json", result)
    if compare_norm:
        del backup, graphs
        result["clipping"] = compare_clipping(opt, _compiled, train, apply, metadata)
        write(out / "paired.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--arm", choices=("nv_norm_mxattn", "mx_norm"), default="nv_norm_mxattn"
    )
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--compare-clipping", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.steps <= 9994:
        parser.error("Expected 1 to 9994 continuation steps")
    with torch.cuda.stream(torch.cuda.Stream()):
        benchmark(args.work, args.output, args.arm, args.steps, args.compare_clipping)
