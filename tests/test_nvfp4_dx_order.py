"""Exercise the unchanged outputs and workspace contract of early expert dX."""

import pytest
import torch


@pytest.mark.parametrize("activation", ["silu", "situ"])
def test_reduce_before_dw(activation):
    from rtx._moe_execution import layout, plan
    from rtx._nvfp4_moe import _config

    phase = "nvfp4_backward" + ("_situ" if activation == "situ" else "")
    for h in (128, 256):
        key = layout((7680, 768, 60, 512, 4, h), _config(4), phase + "_local")[0]
        builder = plan(key)[0]
        steps = [symbol for _, symbol, _, _ in builder.steps]
        assert steps.index("compile_token_reduce") == len(steps) - (
            3 if h == 256 else 1
        )
        assert [builder.buffers[i].shape for i in builder.outputs] == [
            (7680, 768),
            (60 * 2 * h, 768),
            (60 * 768, h),
            (60, 512),
        ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="SM120 required")
@pytest.mark.parametrize("activation", ["silu", "situ"])
@pytest.mark.parametrize("capacity", [512, 1024])
def test_changed_input_graph_gradients(activation, capacity):
    from rtx._nvfp4_moe import _config, _run, prepared
    from tests.test_mxfp8_moe import make_route

    torch.manual_seed(842)
    with torch.cuda.stream(torch.cuda.Stream()):
        n, d, e, c, k, h = 2 * capacity - 1, 768, 8, capacity, 4, 256
        route = make_route(n, e, k, "cuda")
        route.route_weights.requires_grad_()
        x, gu, down = [
            (
                torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.02
            ).requires_grad_()
            for shape in ((n, d), (e, 2 * h, d), (e, d, h))
        ]
        y = prepared(x, gu, down, route, activation=activation)
        pre, product, out = y.grad_fn.saved_tensors[-3:]
        dy = torch.randn_like(x, dtype=torch.float32)
        args = [
            x,
            gu.flatten(0, 1),
            down.flatten(0, 1),
            route.expert_ids,
            route.route_weights,
            route.inverse,
            dy,
            pre.flatten(0, 1),
            product.flatten(0, 1),
            out,
        ]
        phase = "nvfp4_backward" + ("_situ" if activation == "situ" else "")
        assert y.grad_fn.phase == phase + "_local"

        def backward():
            return torch.autograd.grad(
                y, (x, gu, down, route.route_weights), dy, retain_graph=True
            )

        backward()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            actual = backward()
        for _ in range(4):
            dy.normal_()
            with torch.no_grad():
                expected = _run((n, d, e, c, k, h), _config(k), phase, args)
            graph.replay()
            for a, b in zip(actual, expected, strict=True):
                assert a.isfinite().all()
                assert torch.equal(a, b.view_as(a))


def test_trace_labels_follow_early_reduction():
    import gzip
    import json
    from pathlib import Path

    from benchmarks.sparse_stack_report import label

    with gzip.open(
        Path(__file__).resolve().parents[1] / "docs/sparse_stack.json.gz"
    ) as f:
        rows = json.load(f)["rows"]
    for i, r in enumerate(rows.copy()):
        if r["op"] == "Down dW":
            rows[i : i + 4] = [rows[i + j] for j in (1, 3, 0, 2)]
    fields = ("phase", "component", "op", "layer")
    decoded = label([{k: v for k, v in r.items() if k not in fields} for r in rows])
    for a, b in zip(decoded, rows, strict=True):
        assert all(a[k] == b[k] for k in fields)
