"""Preserve both projection operands and the 16-row QK reduction on identical inputs."""

import pytest
import torch

from rtx import _mxfp8_cute as mx
from rtx._mxfp8_cute_batch import _forward
from rtx.experimental_direct_projection import _direct_axes
from rtx.optim._packed_qkv import _axes, _encode

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="Requires SM120",
)

PLAN = [2, 9, 4, 41, 6]


def _sample(m):
    x = torch.randn(m, 48, 64, device="cuda", dtype=torch.bfloat16)
    a = torch.randn(m, 32, device="cuda")
    w = torch.rand(2, 1, 64, device="cuda") + 0.5
    g = torch.rand(16, 1, 1, device="cuda") - 0.5
    tables = [w, g, a.sin(), a.cos()]
    cu = torch.tensor(
        [0, 1, 1, *range(32, m + 1, 32)], device="cuda", dtype=torch.int32
    )
    state = _forward(x, cu, tables, 1024, 1e-5, PLAN, True)
    return cu, tables, state, torch.rand(m * 3072 // 8, device="cuda")


def _check(args, tables, state, draws, tiles):
    dq, dk, dv = args
    x, y, w, g = mx._inverse(dq, dk, tables, state, 6)
    expected = [*_direct_axes(torch.cat((x, y, dv), 1).flatten(1), draws, []), w, g]
    actual = _encode(*args, tables, state, draws, tiles=tiles)
    for ref, out in zip(expected, actual, strict=True):
        assert ref.shape == out.shape and ref.dtype == out.dtype
        assert torch.isfinite(out.float()).all()
        assert torch.equal(ref.view(torch.uint8), out.view(torch.uint8))


@pytest.mark.parametrize("tiles", [1, 2, 4])
def test_exact_inverse_axes(tiles):
    torch.manual_seed(314)
    m = 1024
    _, tables, state, draws = _sample(m)
    dq = torch.randn(m, 16, 64, device="cuda")
    dk = torch.randn_like(dq, dtype=torch.bfloat16)
    dv = torch.randn_like(dk)
    for scale in (1.0, 1e-5, 0.0):
        grads = [v * scale for v in (dq, dk, dv)]
        grads[1][::4] = 0
        grads[2][:, 0] = -0.0
        _check(grads, tables, state, draws, tiles)


def test_inverse_axes_graph_and_guards():
    torch.manual_seed(372)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        cu, tables, state, draws = _sample(1024)
        dy = torch.randn_like(state[0])

        def run():
            return _axes(dy, cu, state, tables, 1024, PLAN, draws)

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = run()
        for _ in range(2):
            draws.uniform_()
            dy.normal_()
            graph.replay()
            for a, b in zip(outputs, run(), strict=True):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        with pytest.raises(ValueError, match="buffer"):
            _axes(dy, cu, state, tables, 1024, PLAN, draws[:-1])
        with pytest.raises(ValueError, match="16-row"):
            _axes(dy, cu, state, tables, 1024, [*PLAN[:4], 1], draws)
