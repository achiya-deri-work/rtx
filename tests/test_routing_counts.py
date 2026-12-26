"""Exact integer loads for the experimental E32 assignment counter."""

import pytest
import torch

from rtx.experimental_routing_counts import counts

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="requires a Blackwell SM12x device",
)


@pytest.mark.parametrize(
    "threads,items", [(128, 0), (512, 0), (512, 2), (128, 1), (128, 4), (256, 8)]
)
def test_counts(threads, items):
    device = torch.device("cuda")
    x = torch.randint(32, (8192, 4), device=device)

    def op(v):
        return counts(v, threads, items)

    torch.library.opcheck(
        counts,
        (x, threads, items),
        test_utils=("test_schema", "test_faketensor", "test_autograd_registration"),
    )

    def check(v, y):
        expected = torch.bincount(v.flatten().cpu(), minlength=32)
        assert torch.equal(y.cpu(), expected)

    for n in (512, 4096, 8192, 16384):
        v = torch.randint(32, (n, 4), device=device)
        check(v, op(v))
    caller = torch.cuda.current_stream()
    side = torch.cuda.Stream()
    side.wait_stream(caller)
    with torch.cuda.stream(side):
        op(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            first = op(x)
            second = op(x)
        for value in [
            torch.zeros_like(x),
            torch.full_like(x, 31),
            torch.arange(x.numel(), device=device).reshape_as(x) % 32,
            torch.randint_like(x, 32),
        ]:
            x.copy_(value)
            graph.replay()
            check(value, first)
            check(value, second)
            assert first.data_ptr() != second.data_ptr()
    caller.wait_stream(side)


def test_guards():
    x = torch.zeros((8192, 4), device="cuda", dtype=torch.int64)
    for ids, nt, i in [
        (x.T, 128, 2),
        (x.float(), 128, 1),
        (x[:5], 128, 2),
        (x, 128, 3),
        (x, 0, 0),
    ]:
        with pytest.raises(ValueError):
            counts(ids, nt, i)
    for i in (0, 4):
        x[0, 1] = -1
        x[0, 2] = 2**32
        assert counts(x, 128, i).sum().item() == x.numel() - 2


def test_two_compiled_calls():
    def pair(a, b):
        return counts(a, 512, 2), counts(b, 512, 2)

    compiled = torch.compile(pair, fullgraph=True, dynamic=False)
    x = torch.randint(32, (8192, 4), device="cuda")
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    base = torch.cuda.current_stream()
    buffers = []
    for i, stream in enumerate(streams):
        stream.wait_stream(base)
        with torch.cuda.stream(stream):
            y = torch.full_like(x, i)
            buffers.append((y, *compiled(x, y)))
    for stream in streams:
        base.wait_stream(stream)
    for y, a, b in buffers:
        assert torch.equal(a.cpu(), torch.bincount(x.cpu().flatten(), minlength=32))
        assert torch.equal(b.cpu(), torch.bincount(y.cpu().flatten(), minlength=32))
