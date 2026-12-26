"""Validate the packed shared-expert performance control independently of the NVFP4 arm."""

import pytest
import torch

from benchmarks.frozen_mx_shared import ROWS, TILES, FrozenMXShared, config
from rtx.experimental_mxfp8_glu import saved_situ


@pytest.mark.parametrize("hidden", [512, 768])
def test_same_weight_grid(hidden):
    grid = config(8192, TILES[0], hidden)
    for n in ROWS:
        for tile in TILES:
            plan = config(n, tile, hidden)
            assert (
                plan.gate_prequant.resolved_weight_quant()
                == grid.gate_prequant.resolved_weight_quant()
            )
            assert plan.down_quant == grid.down_quant
    with pytest.raises(ValueError):
        config(137, TILES[0])


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120",
)
@torch.no_grad()
@pytest.mark.parametrize("hidden", [512, 768])
def test_packed_shared(hidden):
    torch.manual_seed(711)
    x = torch.randn(8192, 768, device="cuda", dtype=torch.bfloat16)
    gu = torch.randn(2 * hidden, 768, device=x.device).mul_(0.02).bfloat16()
    down = torch.randn(768, hidden, device=x.device).mul_(0.02).bfloat16()
    layer = FrozenMXShared(gu, down)
    ref = saved_situ(x, gu, down)
    assert not list(layer.parameters())
    assert torch.isfinite(ref).all()
    gu.zero_()
    down.zero_()
    for n in (128, 512, 8192):
        for gate in TILES:
            actual = layer(x[:n], gate)
            torch.testing.assert_close(actual, ref[:n], atol=0, rtol=0)
    torch.compiler.reset()
    fn = torch.compile(
        layer, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )
    probe = x[:512].clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            torch.testing.assert_close(fn(probe), ref[:512], rtol=0, atol=0)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            out = fn(probe)
        for start in (1024, 0):
            probe.copy_(x[start : start + 512])
            g.replay()
            torch.testing.assert_close(out, ref[start : start + 512], atol=0, rtol=0)
    torch.cuda.current_stream().wait_stream(stream)
