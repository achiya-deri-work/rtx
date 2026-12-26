"""Check every packed byte against scale draws from an integer-only Philox oracle."""

from unittest.mock import patch

import pytest
import torch

from benchmarks.compare_dense_packets import Packet
from benchmarks.reference_ms_eden_rng import MASK, philox4x32
from rtx import experimental_dense_inductor as rounding
from rtx.experimental_direct_projection import _direct_axes
from rtx.experimental_situ_eden import _join_pair
from rtx.kernels import situ_e32

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


def draws(seed, start, count):
    key = (seed & MASK, (seed >> 32) & MASK)
    assert count % 4 == 0
    values = []
    for i in range(start, start + count, 4):
        for word in philox4x32((i, 0, 0, 0), key):
            values.append(min(word, MASK - word))
    return torch.tensor(values, dtype=torch.float32, device="cuda") * 4.6566127342e-10


@pytest.mark.parametrize("kind", ["projection", "down", "gate"])
def test_packet_replay(kind):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), patch.object(situ_e32, "Seeded", Packet):
        keys = torch.tensor([7, 23, 19], dtype=torch.int64, device="cuda")
        m, d = 256, 128
        g = torch.Generator(device="cuda").manual_seed(789)
        y = torch.randn(m, 3 * d, generator=g, device="cuda", dtype=torch.bfloat16)
        x = torch.randn(m, d, generator=g, device="cuda", dtype=y.dtype)
        w = torch.randn(3 * d, d, generator=g, device="cuda", dtype=y.dtype) * 0.02

        def operand(rows, cols):
            return [
                torch.randint(
                    0,
                    256,
                    (rows, cols // 2),
                    device="cuda",
                    dtype=torch.uint8,
                    generator=g,
                ),
                torch.full(
                    (rows, cols // 16), 0.125, dtype=torch.float8_e4m3fn, device="cuda"
                ),
                torch.tensor([1 / 256], device="cuda"),
                torch.rand(128, device="cuda", generator=g),
                torch.rand(cols, rows // 16, device="cuda", dtype=y.dtype, generator=g),
                torch.ones(1, device="cuda"),
            ]

        first, second = operand(2 * d, m), operand(m, 2 * d)
        n = first[4].numel()
        i, j = (512, 512 + n) if kind == "gate" else (512 + n, 512)
        tile = "64x32x128"

        def run():
            if kind == "projection":
                return rounding._axes(y, keys, 1, [x, w], True)
            return rounding._pair(first, second, keys, 1, i, j, kind == "gate", tile)

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = run()
        for seed in (23, -209855574876429, 23):
            keys[1] = seed
            graph.replay()
            if kind == "projection":
                expected = _direct_axes(y, draws(seed, 256, y.numel() // 8), [x, w])
            else:
                expected = _join_pair(
                    [*first, draws(seed, i, n).view_as(first[4])],
                    [*second, draws(seed, j, n).view_as(second[4])],
                    1,
                    "gate_up" if kind == "gate" else "projection",
                    "16x16",
                    "16x16",
                    0,
                    False,
                    tile,
                )
            for a, b in zip(outputs, expected, strict=True):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    torch.cuda.current_stream().wait_stream(stream)
