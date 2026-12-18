"""Compare one padded offset buffer with a graph per packed sequence count.

All inputs have the same token count, maximum length bound and model.
Run with python -m benchmarks.bench_attention_buckets --output buckets.json.
"""
import argparse
import json
from pathlib import Path
import statistics

import torch
import rtx

from .profile_transformer_stack import PACKS, paired, positions, sample


def packs():
    images = PACKS["images"]
    return ([2304] + [2048] * 6 + [1792], images, [n // 2 for n in images for _ in range(2)])


def graph_bytes(graph):
    pool = graph.pool()
    segments = [s for s in torch.cuda.memory_snapshot() if tuple(s["segment_pool_id"]) == pool]
    if not segments:
        raise RuntimeError("CUDA graph pool not found in allocator snapshot")
    return sum(s["total_size"] for s in segments)


def run(depth, automatic):
    from rtx.autotune.attention_plans import _capture, _errors

    torch.manual_seed(913)
    layouts = packs()
    slots = max(map(len, layouts))
    bound = max(map(max, layouts))
    tokens = sum(layouts[0])
    assert all(sum(row) == tokens for row in layouts)
    x = torch.randn(tokens, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    sin, cos, _, _ = positions(layouts[0], 64)
    cu = torch.empty(slots + 1, device="cuda", dtype=torch.int32)
    config = rtx.MXFP8AttentionConfig(qkv_projection="combined", output_storage="mxfp8")
    layers = torch.nn.ModuleList(
        rtx.MXFP8Attention(512, device="cuda", config=config) for _ in range(depth))
    leaves = (x, *layers.parameters())

    def forward(x, sin, cos, offsets):
        for layer in layers:
            x = layer(x, sin=sin, cos=cos, cu_seqlens=offsets, max_seqlen=bound, residual=x)
        return x

    def step(offsets, fn=forward):
        out = fn(x, sin, cos, offsets)
        return out.detach(), *torch.autograd.grad(out, leaves, dy)

    def stage(lengths):
        # Keep the static pointers live, including tables of per-sequence positions.
        s, c, offsets, _ = positions(lengths, 64)
        sin.copy_(s)
        cos.copy_(c)
        cu[:len(offsets)].copy_(offsets)
        cu[len(offsets):].fill_(tokens)

    stage(layouts[-1])
    shared, actual = _capture(step, cu, 3)
    # Apply the sublayer threshold at depth one. Multi-layer comparisons
    # also measure the existing stack screen and same-graph replay noise.
    tolerance = .005 if depth == 1 else .1
    results = []
    exact = []
    try:
        if automatic:
            from torch._dynamo.utils import counters
            from torch._inductor.cudagraph_trees import get_manager
            skipped = counters["inductor"]["cudagraph_skips"]
            compiled = torch.compile(forward, fullgraph=True, dynamic=False, options={"triton.cudagraphs": True})

            def auto_step():
                torch.compiler.cudagraph_mark_step_begin()
                return step(cu, compiled)

            for _ in range(5):
                auto_step()
            manager = get_manager(torch.cuda.current_device(), create_if_none_exists=False)
            if manager is None or not manager.roots or counters["inductor"]["cudagraph_skips"] != skipped:
                raise RuntimeError("Inductor skipped CUDA graph capture")
        for lengths in layouts:
            stage(lengths)
            offsets = cu[:len(lengths) + 1]
            graph, expected = _capture(step, offsets, 2)
            exact.append((graph, expected))
            shared.replay()
            errors = _errors(expected, actual, float("inf"))
            previous = tuple(x.clone() for x in expected)
            graph.replay()
            repeat = _errors(previous, expected, float("inf"))
            del previous
            if repeat is None or max(repeat) > tolerance or repeat[0] != 0:
                raise ValueError(f"exact graph replay variation {repeat}")
            if errors is None or errors[0] != 0 or max(errors) > tolerance:
                raise ValueError(f"padded replay errors {errors}")
            row = dict(lengths=lengths, relative_l2=errors, repeat_l2=repeat, pool_bytes=graph_bytes(graph))
            if automatic:
                auto_errors = _errors(actual, auto_step(), tolerance)
                if auto_errors is None or auto_errors[0] > .01:
                    raise ValueError("compiled replay failed the attention screen")
                row.update(automatic_errors=auto_errors, automatic_ms=sample(auto_step))
            if len(lengths) == slots:
                row["manual_ms"] = sample(shared.replay)
            else:
                row["paired"] = paired(graph.replay, shared.replay, dict(slots=slots))
            results.append(row)
        # Revisit an earlier layout after the last slot and table mutation.
        stage(layouts[0])
        exact[0][0].replay()
        shared.replay()
        if _errors(exact[0][1], actual, tolerance) is None:
            raise ValueError("revisited pack failed")
        return dict(torch=str(torch.__version__), gpu=torch.cuda.get_device_name(), seed=913, depth=depth,
                    tokens=tokens, bound=bound, slots=slots, rows=results, shared_bytes=graph_bytes(shared),
                    separate_bytes=sum(row["pool_bytes"] for row in results))
    finally:
        torch.cuda.synchronize()
        shared.reset()
        for graph, _ in exact:
            graph.reset()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--automatic", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.depth < 1:
        parser.error("depth must be positive")
    with torch.cuda.stream(torch.cuda.Stream()):
        data = run(args.depth, args.automatic)
    args.output.write_text(json.dumps(data, allow_nan=False, indent=2))
    print(data["separate_bytes"], data["shared_bytes"])
    for row in data["rows"]:
        print(len(row["lengths"]), row["paired"]["summary"] if "paired" in row else statistics.median(row["manual_ms"]))
