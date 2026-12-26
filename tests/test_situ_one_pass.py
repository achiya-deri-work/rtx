"""Compare all fourteen fused payloads with independent preparation launches."""

import pytest
import torch

from benchmarks.situ_one_pass import pack
from rtx.experimental_situ_moe import _scatter, _square_weights

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="Requires SM120",
)


def reference(x, g, w, inv, dx, panel):
    e = g.shape[0]
    f = x.new_tensor([1 / 128, 1 / 1024, 1 / 16, 1 / 1024], dtype=torch.float32)
    eq = f.new_ones(x.shape[0])
    return [
        eq,
        f,
        *_square_weights(g.flatten(0, 1), f[1:2], e, True, True, dx),
        *_square_weights(w.flatten(0, 1), f[3:], e, False, True, panel),
        *_scatter(x, f[:1], eq, inv, True),
    ]


@pytest.mark.parametrize(
    "d,dx,panel,k", [(512, 0, 0, 4), (768, 384, 384, 4), (1024, 0, 512, 8)]
)
def test_bytes(d, dx, panel, k):
    e = 8
    n = 512
    torch.manual_seed(711)
    with torch.cuda.stream(torch.cuda.Stream()):

        def bf(*shape):
            return torch.empty(*shape, device="cuda", dtype=torch.bfloat16)

        x = bf(n * d + 1)[1:].view(n, d)
        g = bf(e, 256, d)
        w = bf(e, d, 128)
        inv = torch.arange(n * k, device="cuda").view(n, k)
        graphs = []
        for order, stream in (("mixed", False), ("first", True), ("last", False)):
            pack(x, g, w, inv, dx, panel, order, stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                result = pack(x, g, w, inv, dx, panel, order, stream)
            graphs.append((graph, result))
        for std in (0.0, 1e-6, 0.02, 0.5):
            x.normal_(std=std * 50)
            g.normal_(std=std)
            w.normal_(std=std)
            inv.copy_(torch.randperm(n * k, device="cuda").view(n, k))
            ref = reference(x, g, w, inv, dx, panel)
            for graph, actual in graphs:
                for t in actual:
                    t.view(torch.uint8).fill_(170)
                graph.replay()
                for i, (a, b) in enumerate(zip(actual, ref, strict=True)):
                    assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), (
                        i,
                        std,
                    )


def test_reject_partial_or_misaligned_geometry():
    x = torch.zeros(256, 512, device="cuda", dtype=torch.bfloat16)
    g = x.new_zeros(4, 256, 512)
    w = x.new_zeros(4, 512, 128)
    inv = torch.arange(256 * 4, device=x.device).view(256, 4)
    for args in (
        (x[:128], g, w, inv, 0, 0),
        (x, g, w, inv, 0, 384),
        (x, g, w, inv, 24, 0),
        (x, g, w, inv.int(), 0, 0),
        (x, g, w, inv[:, :3], 0, 0),
        (x, g, w[:, :384], inv, 0, 0),
    ):
        with pytest.raises(ValueError):
            pack(*args, "mixed", False)
    with pytest.raises(ValueError):
        pack(x, g, w, inv, 0, 0, "unknown", False)
