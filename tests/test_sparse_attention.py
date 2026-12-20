"""Check the actual sparse encoder attention geometry and independent sequences."""

import pytest
import torch

from benchmarks.train_sparse_mlm import DEPTH, LENGTH, TOKENS, Block, D, Encoder


def test_mxfp8_attention_preserves_parameter_layout():
    with torch.device("meta"):
        control = Encoder("silu")
        model = Encoder("silu", attention="mxfp8")
    model.load_state_dict(control.state_dict(), strict=True)
    assert len(model.blocks) == DEPTH
    assert sum(p.numel() for p in model.parameters()) == 302625040
    assert [n for n, _ in model.named_parameters()] == [
        n for n, _ in control.named_parameters()
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="RTX CUDA required")
@pytest.mark.parametrize("scale", [0.02, 1.0])
def test_sparse_attention_boundaries_and_gradients(scale):
    torch.manual_seed(841)
    layer = Block("silu", attention="mxfp8").cuda()
    control = Block("silu").cuda()
    control.load_state_dict(layer.state_dict(), strict=True)
    x = torch.randn(TOKENS, D, device="cuda", dtype=torch.bfloat16)
    x.mul_(scale).requires_grad_()
    cu = torch.arange(0, TOKENS + 1, LENGTH, dtype=torch.int32, device="cuda")
    phase = torch.outer(
        torch.arange(LENGTH), 10000.0 ** (-torch.arange(32) / 32)
    ).cuda()
    sin, cos = phase.sin(), phase.cos()
    inputs = sin.repeat(TOKENS // LENGTH, 1), cos.repeat(TOKENS // LENGTH, 1), cu
    y = layer.attention(x, *inputs)
    with torch.no_grad():
        # BF16 residual rounding can dominate a small update on a large input.
        ref = control.attention(x, sin, cos, add_residual=False).float()
        update = layer.attention(x, *inputs, add_residual=False).float()
        relative = (ref - update).norm() / ref.norm()
        residual_error = (y.float() - x.float() - update).norm() / y.float().norm()
        print(
            "update relative L2",
            relative.item(),
            "residual rounding",
            residual_error.item(),
        )
        assert residual_error < 0.004
        assert relative < 0.15
        other = x.detach().clone()
        other[LENGTH:].normal_(std=scale)
        changed = layer.attention(other, *inputs)
        torch.testing.assert_close(y[:LENGTH], changed[:LENGTH], rtol=0, atol=0)
        assert not torch.equal(y[LENGTH:], changed[LENGTH:])
    dx, *dw = torch.autograd.grad(
        y[:LENGTH].float().square().mean(),
        (
            x,
            layer.pre.weight,
            layer.qkv.weight,
            layer.out.weight,
        ),
    )
    assert not dx[LENGTH:].count_nonzero()
    assert all(g.isfinite().all() and g.count_nonzero() for g in (dx, *dw))
