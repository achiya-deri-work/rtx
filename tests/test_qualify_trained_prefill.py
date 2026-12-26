"""Matched rotating inputs and dense SiTU control on the trained D512 grid."""

from types import SimpleNamespace

import pytest
import torch

from benchmarks.dense_prefill_mx import TILES, D, FrozenDense, H, Tile, config
from benchmarks.qualify_trained_prefill import SHAPES, base, windows
from rtx.experimental_mxfp8_glu import saved_situ


@pytest.mark.parametrize("shape", SHAPES)
def test_windows(shape):
    held = torch.arange(16 * 8 * 513).reshape(16, 8, 513)
    inputs, digests = windows(held, shape)
    assert len(inputs) == 16
    assert len(digests) == min(16, 128 // shape[0])
    assert all(r.is_contiguous() and r.shape == shape for r in inputs)
    assert torch.equal(inputs[0], held.view(-1, 513)[: shape[0], : shape[1]])
    if shape == (16, 512):
        assert torch.equal(inputs[0], inputs[8])
    with pytest.raises(ValueError, match="Repeated"):
        windows(held.zero_(), shape)


@pytest.mark.parametrize(("width", "hidden"), ((D, H), (1024, 2560)))
def test_pack_layout(width, hidden):
    ref = config(8192, TILES[0], width, hidden)
    for b, t in SHAPES:
        for tile in TILES:
            c = config(b * t, tile, width, hidden)
            assert (
                c.gate_prequant.resolved_weight_quant()
                == ref.gate_prequant.resolved_weight_quant()
            )
            assert c.down_quant == ref.down_quant


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120",
)
@pytest.mark.parametrize(("width", "hidden"), ((D, H), (1024, 2560)))
@torch.no_grad()
def test_packed_mx_dense(tmp_path, width, hidden):
    torch.manual_seed(712)
    x = torch.randn(8192, width, device="cuda").bfloat16()
    gu = (torch.randn(2 * hidden, width, device="cuda") * 0.02).bfloat16()
    w = (torch.randn(width, hidden, device="cuda") * 0.02).bfloat16()
    ref = saved_situ(x, gu, w)
    net = FrozenDense(
        SimpleNamespace(
            gate_up_proj=SimpleNamespace(weight=gu), down_proj=SimpleNamespace(weight=w)
        ),
        base.POLICY,
        tmp_path,
    )
    assert not list(net.parameters())
    gu.zero_()
    w.zero_()
    for b, t in SHAPES:
        for name in TILES:
            torch.testing.assert_close(
                net.apply_plan(x[: b * t], Tile(name)), ref[: b * t], rtol=0, atol=0
            )
