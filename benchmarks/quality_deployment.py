"""Reload exact trained schedules, check assignments and gradients, then time full FFNs."""

import itertools
import json
import math
import time
from pathlib import Path
from statistics import median
from unittest.mock import patch

from .quality_promotion import ARMS, SEED, environment, fixture
from .quality_replay import block_order
from .search_learning import EXPERT, MLP, ROUTE, write

AFFINITY = "balanced_router_affinity"
GAP = 4
BATCHES = 4


def read_runs(root, case, env, *, arms=ARMS):
    expected = {ROUTE, EXPERT, AFFINITY} if case["spec"]["experts"] else {MLP}
    runs = {}
    for arm in arms:
        out = root / f"{case['index']}-{arm}"
        record = json.loads((out / "result.json").read_text())
        if record["env"] != env or record["case"] != case or record["arm"] != arm:
            raise ValueError("cold run changed")
        if record["errors"] or {s["family"] for s in record["searches"]} != expected - {
            AFFINITY
        }:
            raise ValueError("missing tuner or compile errors")
        ids = {
            w["family"]: w["config_id"] for w in record["winners"] if not w["fallback"]
        }
        if ids.keys() != expected:
            raise ValueError(f"missing {arm} winners {ids}")
        runs[arm] = record
    return runs


def reload_layer(case, cache, record):
    import torch

    from rtx.autotune import winners

    load = winners.load_runtime_winner
    expected = {w["family"]: w["config_id"] for w in record["winners"]}
    resolved = {}

    def checked(key, *args, **kwargs):
        if Path(kwargs["root"]).resolve() != cache.resolve():
            raise RuntimeError("unexpected cache directory")
        config = load(key, *args, **kwargs)
        if config is None:
            raise RuntimeError(f"cache miss for {key.family}")
        data = json.loads((cache / key.relative_path).read_text())
        if data["config_id"] != expected[key.family]:
            raise RuntimeError("winner changed")
        resolved[key.family] = data["config_id"]
        return config

    with (
        patch.object(winners, "load_runtime_winner", checked),
        patch.object(
            winners,
            "save_runtime_winner",
            side_effect=RuntimeError("unexpected retune"),
        ),
    ):
        layer, x, dy = fixture(case, cache, record["level"], arm=record["arm"])
        torch.cuda.synchronize()
        start = time.monotonic()
        y = layer(x)
        torch.autograd.grad(y, (x, *layer.parameters()), dy)
        torch.cuda.synchronize()
        latency = time.monotonic() - start
    if resolved != expected:
        raise RuntimeError(f"expected {expected}, loaded {resolved}")
    return layer, x, dy, latency, resolved


def capture(layer, x, dy, sparse):
    import torch

    # Expose the exact hard assignments already used by this FFN. The input is
    # a flat 2D tensor, with no shared expert. Same calls as BalancedMoE.forward.
    if sparse:
        from rtx.moe import _dispatch_experts, _regular_expert_spec

        spec = _regular_expert_spec(layer._expert_spec)

        def forward(value):
            route = layer.router(value)
            y = _dispatch_experts(
                value, layer.gate_up.weight, layer.down.weight, *route, spec, True
            )
            return y, route.expert_ids
    else:

        def forward(value):
            return layer(value), None

    fn = torch.compile(
        forward, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )
    leaves = (x, *layer.parameters())

    def step():
        y, ids = fn(x)
        return (y, *torch.autograd.grad(y, leaves, dy)), ids

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    step()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - allocated
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        tensors, ids = step()
    graph.replay()
    torch.cuda.synchronize()
    return graph, tensors, ids, step, peak


def diff(reference, other):
    import torch

    rows = []
    for a, b in zip(reference, other, strict=True):
        if a.shape != b.shape or a.dtype != b.dtype:
            raise RuntimeError("metadata changed")
        rows.append(
            (a.float() - b.float()).norm() / a.float().norm().clamp_min(1.0e-10)
        )
    result = torch.stack(rows).tolist()
    if not all(math.isfinite(x) for x in result):
        raise ValueError("nonfinite discrepancy")
    return result


def assignments(ids, tokens):
    import torch

    if ids is None:
        return None
    return torch.zeros(
        (len(ids), tokens), device=ids.device, dtype=torch.bool
    ).scatter_(1, ids.long(), True)


def compare_batches(captures, inputs, count=BATCHES):
    import torch

    reference = "current"
    x, dy = inputs[reference]
    generator = torch.Generator(device=x.device).manual_seed(SEED + 811)
    audit = []
    for i in range(count):
        if i:
            with torch.no_grad():
                x.normal_(generator=generator)
                dy.normal_(generator=generator)
                for arm, (other, grad) in inputs.items():
                    if arm != reference:
                        other.copy_(x)
                        grad.copy_(dy)
        values = {}
        for arm, (g, tensors, ids, step, _) in captures.items():
            g.replay()
            assignment = assignments(ids, len(x))
            row = {"relative_l2": diff(captures[reference][1], tensors)}
            if assignment is not None:
                if arm == reference:
                    base = assignment
                row["changed_tokens"] = (base ^ assignment).any(0).sum().item()
                row["ordered_differences"] = (
                    (captures[reference][2] != ids).sum().item()
                )
            if i == 1:
                fresh, fresh_ids = step()
                row["recapture_l2"] = diff(fresh, tensors)
                if ids is not None and not torch.equal(ids, fresh_ids):
                    raise ValueError("CUDA graph replay changed assignments")
            values[arm] = row
        audit.append(values)
    return audit


def timed(graphs, *, warmup_ms=0):
    import torch

    from .tuning_regression import observe

    blocks = []
    # Use one repeat count for the entire group, calibrated before measuring.
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(6):
        graphs["current"].replay()
    end.record()
    end.synchronize()
    repeats = max(3, min(96, math.ceil(120 / start.elapsed_time(end))))
    warmups = max(5, math.ceil(warmup_ms * 6 / (len(graphs) * start.elapsed_time(end))))
    for i in range(4):
        if i:
            time.sleep(GAP)
        before = observe()
        order = block_order(graphs, i)
        events = [torch.cuda.Event(enable_timing=True) for _ in range(len(order) + 1)]
        for _ in range(warmups):
            for g in graphs.values():
                g.replay()
        events[0].record()
        for arm, event in zip(order, events[1:], strict=True):
            for _ in range(repeats):
                graphs[arm].replay()
            event.record()
        events[-1].synchronize()
        blocks.append(
            {
                "order": order,
                "ms": [
                    a.elapsed_time(b) / repeats for a, b in itertools.pairwise(events)
                ],
                "before": before,
                "after": observe(),
            }
        )
    return blocks, repeats


def replay(root, case, out, *, arms=ARMS, warmup_ms=0):
    import torch

    env = environment()
    runs = read_runs(root, case, env, arms=arms)
    captures, inputs, layers, metadata = {}, {}, {}, {}
    for arm, record in runs.items():
        cache = root / f"{case['index']}-{arm}" / "cache"
        layer, x, dy, latency, ids = reload_layer(case, cache, record)
        if layers:
            if not all(
                torch.equal(a, b)
                for a, b in zip(
                    layer.parameters(), layers["current"].parameters(), strict=True
                )
            ):
                raise ValueError("initial weights changed")
            if not all(
                torch.equal(a, b)
                for a, b in zip((x, dy), inputs["current"], strict=True)
            ):
                raise ValueError("input changed")
        layers[arm] = layer
        inputs[arm] = (x, dy)
        captures[arm] = capture(layer, x, dy, bool(case["spec"]["experts"]))
        metadata[arm] = {
            "resolved": ids,
            "reload_seconds": latency,
            "peak_bytes": captures[arm][-1],
        }
        print("loaded", arm, ids, flush=True)
    batches = compare_batches(captures, inputs)
    blocks, repeats = timed({k: v[0] for k, v in captures.items()}, warmup_ms=warmup_ms)
    write(
        out / "result.json",
        {
            "case": case,
            "env": env,
            "arms": metadata,
            "batches": batches,
            "blocks": blocks,
            "repeats": repeats,
            "gap": GAP,
            "warmup_ms": warmup_ms,
            "tensors": ["output", "input", *dict(layers["current"].named_parameters())],
        },
    )
    print(
        case["index"],
        [
            round(
                median(
                    v
                    for k, v in zip(blocks[0]["order"], blocks[0]["ms"], strict=True)
                    if k == a
                ),
                4,
            )
            for a in arms
        ],
    )
