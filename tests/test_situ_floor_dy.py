"""Verify CTA bounds and exact replay for the E32 token gradient study."""

import pytest
import torch
from test_situ_eden import gpu

from benchmarks import situ_floor_dy as study
from benchmarks.situ_slot_dy import fake


@pytest.mark.parametrize("cols", [16, 32, 64, 128])
def test_row_bijection(cols):
    def address(row, pair):
        mask = (row // (128 // cols) % 4) ^ ((row // 16) * min(4, cols // 8))
        return row * (cols // 2) + (pair ^ mask)

    writes = [
        address(t // (cols // 16), t % (cols // 16) * 8 + j)
        for t in range(4 * cols)
        for j in range(8)
    ]
    assert sorted(writes) == list(range(32 * cols))
    reads = [
        address(t % 4 * 16 + j, t // 8) for t in range(4 * cols) for j in range(16)
    ]
    assert sorted(reads) == [j // 2 for j in range(64 * cols)]


@gpu
@pytest.mark.parametrize("n", [4096, 8192])
def test_replay(n):
    torch.manual_seed(175)
    with torch.cuda.stream(torch.cuda.Stream()):
        g = torch.randn(n, 512, device="cuda")
        inv = torch.randperm(n * 4, device="cuda").reshape(n, 4)
        index = (inv.flatten().argsort() // 4).int()
        signs = torch.rand(128, device="cuda")
        ref = fake(g, inv, index, signs, "tile")
        out = [torch.empty_like(t) for t in ref]
        g[::3] = 0
        g[::11, ::4] = -0.0
        index[::27] = -1
        graphs = []
        for key in (
            "current",
            "safe128",
            "basic_16_0",
            "pair_32_0",
            "fast_64_0",
            "safe_128_0",
            "safe_64_128",
            "current/2",
        ):
            dst = ref if key == "current" else out
            study.prepare(g, inv, index, signs, dst, key)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                study.prepare(g, inv, index, signs, dst, key)
            graphs.append(graph)
        for std in (1.0, 1e-26):
            g[1::3].normal_(std=std)
            signs.uniform_()
            for i, graph in enumerate(graphs):
                for v in out:
                    v.view(torch.uint8).fill_(165)
                graph.replay()
                if i:
                    for a, b in zip(ref, out, strict=True):
                        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
