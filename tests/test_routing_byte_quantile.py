"""Exact wide column prices, including partial panels and changed graph inputs."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="SM120 required")


@pytest.mark.parametrize(
    "n,e,rank",
    [
        (4096, 33, 0),
        (7680, 60, 512),
        (7681, 60, 1),
        (8191, 64, 8190),
        (8192, 48, 4096),
        (15360, 60, 1024),
        (15361, 60, 1),
        (16384, 64, 8192),
        (16385, 33, 16384),
        (30720, 60, 2048),
        (30721, 60, 1),
        (32768, 64, 0),
        (8193, 128, 8192),
        (16384, 128, 512),
        (30721, 128, 0),
        (32768, 128, 1024),
    ],
)
def test_column_prices(n, e, rank):
    from rtx._routing_hard import quantile

    torch.manual_seed(841)
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.randn(n, e, device="cuda")
        quantile(x, rank, 1024, True)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            price = quantile(x, rank, 1024, True)
        for _ in range(5):
            x.normal_()
            x[:, 0] = 0
            x[::2, 0] = -0.0
            x[:, 1].round_()
            x[: rank + 1, 2] = torch.inf
            x[:, 3] = -torch.inf
            x[0, 4] = torch.nan
            g.replay()
            original = quantile(x, rank, 256, True)
            assert torch.equal(price.view(torch.int32), original.view(torch.int32))
            torch.testing.assert_close(
                price,
                x.sort(dim=0, descending=True).values[rank],
                rtol=0,
                atol=0,
                equal_nan=True,
            )
