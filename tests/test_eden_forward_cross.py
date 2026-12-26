"""Check all three diagnostic arms against the separate original operators."""

import pytest
import torch

from benchmarks import train_eden_projection as train
from benchmarks.eden_forward_cross import EXTRA, crossed, intervention


@pytest.mark.parametrize("arm", EXTRA)
def test_exclusive_gradient_branch(arm):
    def op(k):
        return lambda x, w: (k * x) * w

    a = torch.tensor(2.0, requires_grad=True)
    b = torch.tensor(3.0, requires_grad=True)
    values = {"mx": 1, "fixed": 2, "nv": 2, "bf": 3}
    f, g = EXTRA[arm]
    y = crossed(arm, op(1), op(2), op(3), (a, b))
    assert y.item() == values[f] * 6
    dx, dw = torch.autograd.grad(y, (a, b))
    assert (dx.item(), dw.item()) == (values[g] * 3, values[g] * 2)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
@pytest.mark.parametrize("kind", ["attention", "mlp"])
def test_fullgraph_crossed_layers(kind):
    from rtx.models import DecoderConfig, DecoderOnlyTransformer

    torch.manual_seed(85)
    device = "cuda"
    cfg = DecoderConfig(
        vocab_size=257,
        max_seq_len=512,
        num_layers=1,
        hidden_size=768,
        intermediate_size=1280,
        num_attention_heads=12,
        mlp_activation="situ",
    )
    source = DecoderOnlyTransformer(cfg, device=device).layers[0]
    x = torch.randn(
        4, 512, 768, device=device, dtype=torch.bfloat16, requires_grad=True
    )
    if kind == "attention":

        def build(mode):
            return train.Projection(source.self_attn.qkv_proj, mode, True, tokens=2048)

        dy = torch.randn(4, 512, 2304, device=device, dtype=x.dtype)
    else:

        def build(mode):
            return train.StackSiTU(source.mlp, mode)

        dy = torch.randn_like(x)

    def run(model):
        fn = torch.compile(
            model, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
        torch.manual_seed(314)
        y = fn(x)
        grads = torch.autograd.grad(y, (x, *model.parameters()), dy)
        return y.detach(), grads

    refs = {
        k: run(build(mode))
        for k, mode in (("bf", "bf16"), ("mx", "mx"), ("nv", "fixed"))
    }
    for arm, (f, g) in EXTRA.items():
        with intervention(arm):
            variant = build(f)
        y, grads = run(variant)
        ref = refs["nv" if f == "fixed" else "mx"][0]
        torch.testing.assert_close(y, ref, rtol=0, atol=0)
        for actual, wanted in zip(grads, refs[g][1], strict=True):
            torch.testing.assert_close(actual, wanted, rtol=0, atol=0)


def test_symmetric_effects():
    from benchmarks.report_eden_gradient_split import EXTRA as audited
    from benchmarks.report_eden_gradient_split import cross_effects

    assert EXTRA == audited
    result = cross_effects(
        {
            "mx": 1.0,
            "nv-mx": 1.1,
            "mx-nv": 1.05,
            "fixed": 1.2,
            "mx-bf": 0.99,
            "both": 1.07,
        }
    )
    assert result["interaction"] == pytest.approx(0.05)
    assert result["forward_at_bf"] == pytest.approx(0.08)
    assert result["forward_mean_effect"] == pytest.approx(0.125)
    assert result["backward_mean_effect"] == pytest.approx(0.075)
    assert result["forward_mean_effect"] + result[
        "backward_mean_effect"
    ] == pytest.approx(result["total"])
