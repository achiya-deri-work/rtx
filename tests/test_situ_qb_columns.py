"""Check both stages of the E128 fused pricing kernel on changing inputs."""

import pytest
import torch
from test_situ_eden import gpu

from benchmarks.situ_qb_columns import hard, qb_columns


@gpu
@pytest.mark.parametrize("warps", [4, 8, 16, 32])
def test_price_columns(warps):
    torch.manual_seed(872)
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.randn((32768, 128), device="cuda")
        p = torch.randn((128,), device="cuda")
        scratch = torch.empty((128, 32768), device="cuda")
        out = torch.empty_like(p)
        qb_columns(x, p, scratch, out, warps)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            qb_columns(x, p, scratch, out, warps)
        for mode in ("normal", "ties", "zero", "special", "near"):
            x.normal_()
            p.normal_()
            if mode == "ties":
                x.round_()
                p.round_()
            if mode == "zero":
                x.zero_()
                x[1::2, ::2] = -0.0
                p.zero_()
            if mode == "special":
                x[::16, 0] = torch.inf
                x[::16, 1] = -torch.inf
                x[::32, 2] = torch.nan
            if mode == "near":
                p.fill_(0.5)
                x.mul_(1e-7).add_(0.5)
            graph.replay()
            cutoff = hard.warp_quantile(x - p, 4, 128)
            expected = x - cutoff[:, None]
            torch.testing.assert_close(
                scratch.T, expected, rtol=0, atol=0, equal_nan=True
            )
            prices = hard.quantile(expected, 1024, 1024, True)
            assert torch.equal(prices.view(torch.int32), out.view(torch.int32))
            torch.testing.assert_close(
                out,
                expected.sort(dim=0, descending=True).values[1024],
                rtol=0,
                atol=0,
                equal_nan=True,
            )
