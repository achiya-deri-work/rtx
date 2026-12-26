"""Training and native evaluation use only the requested MXFP8 forwards."""

import pytest
import torch

from benchmarks import train_eden_projection as train
from benchmarks.eden_forward_scope import SCOPES, scoped


@pytest.mark.parametrize("scope", SCOPES)
def test_roles(scope):
    original = train.Projection
    with scoped(scope):
        layers = {
            "qkv": train.Projection(
                torch.nn.Linear(768, 2304, bias=False, device="meta"), "fixed", True
            ),
            "o": train.Projection(
                torch.nn.Linear(768, 768, bias=False, device="meta"), "fixed", True
            ),
            "situ": train.StackSiTU(torch.nn.Identity(), "fixed"),
        }
    assert train.Projection is original
    for k, layer in layers.items():
        mode = "mx" if k == scope or scope == "all" else "fixed"
        assert layer.mode == mode
        layer.eval()
        layer.mode = "bf16"
        assert layer.mode == "bf16"
        layer.mode = "fixed"
        assert layer.mode == mode
        layer.train()
        assert layer.mode == mode
