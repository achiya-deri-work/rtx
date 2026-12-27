"""Performance admission and execution of calibrated SM120 projections."""

import pytest
import torch

import rtx
from rtx._inference_linear import _choice, _configs, _Regional, _seed
from rtx.configs.nvfp4 import NVFP4Problem

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


def test_requires_four_consistent_wins():
    assert _choice((1.05,) * 4, 1).packed
    for ratios in [(), (1.2,) * 3, (1.3, 1.2, 1.1, 1.04999), (1.3, 1.3, 1.3, float("nan"))]:
        assert not _choice(ratios, 1).packed


def test_requires_dynamic_rtx_layer():
    with rtx.inference() as session:
        with pytest.raises(TypeError, match="dynamic"):
            session.prepare_linear(torch.nn.Linear(2, 2), torch.ones(2))
        with pytest.raises(ValueError, match="BF16 CUDA"):
            session.prepare_linear(rtx.MXFP8Linear(128, 128, device="cpu"), torch.ones(128))


@gpu
@pytest.mark.parametrize("cls", [rtx.MXFP8Linear, rtx.NVFP4Linear])
def test_prepared_projection(cls, tmp_path):
    layer = cls(1024, 1024, device="cuda", autotune_cache_dir=tmp_path).eval()
    x = torch.randn(4096, 1024, device="cuda", dtype=torch.bfloat16)
    with rtx.inference(policy=rtx.AutotunePolicy(max_trials=2)) as session:
        obj = session.prepare_linear(layer, x)
        assert 0 < obj.choice.trials <= 2
        assert len(obj.choice.groups) == 4
        assert obj.choice.packed == (min(obj.choice.groups) >= 1.05)
        assert torch.equal(obj(x), layer(x))
        x.normal_()
        expected = layer(x)
        if cls is rtx.NVFP4Linear:
            # Exercise the independent factor buffers even when a noisy device
            # or a fast dynamic schedule vetoes the packed projection.
            seed = _seed(layer, x)
            config = next(
                c for c in _configs(seed, False, 1024) if not c.rejection(NVFP4Problem(4096, 1024, 1024))
            )
            candidate = _Regional(layer.weight, config)
            assert torch.equal(torch.compile(candidate, fullgraph=True)(x), expected)
        layer.weight.zero_()
        compiled = torch.compile(obj, fullgraph=True)
        assert torch.equal(compiled(x.view(4, 1024, 1024)).view_as(x), expected)
        with pytest.raises(ValueError, match="shape"):
            obj(x[:2048])
        with pytest.raises(ValueError, match="BF16"):
            obj(x.float())
    with pytest.raises(RuntimeError, match="no_grad"):
        obj(x)
