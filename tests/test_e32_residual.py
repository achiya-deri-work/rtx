"""E32 compiled residual and inverse-RMS bit agreement with live slot orders."""

import pytest
import torch

from benchmarks.e32_residual import NORMS, TILES, norm, residual
from rtx.experimental_situ_moe import _reduce


def _reference(z, gain):
    a = z.float()
    inv = torch.rsqrt(a.square().mean(-1, True) + 1e-6)
    return z, (a * inv * gain.float()).bfloat16(), inv


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (12, 0)
    or torch.__version__.split(".")[:2] != ["2", "15"],
    reason="Requires the SM120 Torch 2.15 reduction order",
)
def test_fold_matches_inductor():
    torch.manual_seed(741)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.no_grad():

        def make(rows):
            return torch.randn(rows, 512, device="cuda", dtype=torch.bfloat16)

        x, shared, skip = make(32768), make(8192), make(8192).view(16, 512, 512)
        gain = make(1).view(512)
        weights = torch.randn((32, 1024), device="cuda")
        inverse = torch.randperm(32768, device="cuda").view(8192, 4)
        ids = torch.argsort(inverse.flatten()).view(32, 1024) // 4
        args = (x, ids, weights, inverse, shared, skip)
        shifted = gain.new_empty(513)[1:]
        with pytest.raises(ValueError, match="Unaligned"):
            norm(*args, shifted, "norm2")
        with pytest.raises(ValueError, match="contiguous"):
            norm(*args, make(2).flatten()[::2], "norm2")
        ref = torch.compile(_reference, fullgraph=True, dynamic=False)
        ref(skip, gain)

        def launch():
            return [(residual(*args, k),) for k in TILES] + [
                norm(*args, gain, k) for k in NORMS
            ]

        launch()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = launch()
        for mag in (0.0, 1.0, 1e-5, 1e6):
            x.normal_(std=mag)
            shared.normal_(std=mag)
            skip.normal_(std=mag)
            inverse.copy_(torch.randperm(32768, device="cuda").view(8192, 4))
            ids.copy_(torch.argsort(inverse.flatten()).view(32, 1024) // 4)
            # Force the actual training graph's BF16 boundary before the RMS
            # reduction. Compiling a standalone chain can drop that cast.
            routed = _reduce(x, ids, weights, inverse, True)
            z = (skip.float() + (routed + shared.float()).view_as(skip)).bfloat16()
            expected = ref(z, gain)
            graph.replay()
            for tile, actual in zip((*TILES, *NORMS), outputs, strict=True):
                for i in (0, 2, 1) if len(actual) == 3 else (0,):
                    assert torch.equal(
                        actual[i].view(torch.uint8), expected[i].view(torch.uint8)
                    ), (
                        tile,
                        mag,
                        i,
                        (actual[i] != expected[i]).sum().item(),
                    )
    torch.cuda.current_stream().wait_stream(stream)
