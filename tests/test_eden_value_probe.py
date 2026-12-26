"""V-only interventions must preserve Q, K and the local training rule."""

import pytest
import torch

from benchmarks.eden_value_probe import ARMS, STUDIES, Value, rms_gain
from benchmarks.train_eden_projection import Projection


def test_gain_keeps_zero_finite_and_reproduces_norm():
    x = torch.tensor([[0.0, 0.0], [3.0, 4.0], [1.0, 1.0], [0.0, 0.0]])
    packed = torch.tensor([[0.0, 0.0], [0.0, 2.0], [0.0, 0.0], [1.0, 2.0]])
    gain = rms_gain(x, packed)
    torch.testing.assert_close(gain, torch.tensor([1.0, 2.5, 1.0, 0.0]))
    assert torch.isfinite(gain).all()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
def test_values_and_gradients():
    torch.manual_seed(51)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    d = 768
    layer = torch.nn.Linear(d, 3 * d, bias=False, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(2, 256, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn(2, 256, 3 * d, device="cuda", dtype=torch.bfloat16)

    def run(op):
        compiled = torch.compile(
            op, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
        torch.manual_seed(85)
        y = compiled(x)
        grads = torch.autograd.grad(y, (x, layer.weight), dy)
        return y.detach(), grads, torch.cuda.get_rng_state()

    native, ref, state = run(Projection(layer, "fixed", True))
    exact = layer(x).detach()
    for study in STUDIES:
        for arm in ARMS:
            op = Value(layer, "fixed", True, study=study, intervention=arm)
            y, grads, rng = run(op)
            torch.testing.assert_close(grads, ref, rtol=0, atol=0)
            assert torch.equal(rng, state)
            assert torch.equal(y[..., : 2 * d], native[..., : 2 * d])
            v = y[..., 2 * d :]
            raw = native[..., 2 * d :]
            assert torch.isfinite(v).all()
            delta = (v.float() - raw.float()).norm() / raw.float().norm()
            if arm == "control":
                if study == "gain":
                    assert torch.equal(raw, v)
                else:
                    assert delta < 0.0005
            elif study == "restore":
                assert 0.05 < delta < 0.17
                if arm == "xw":
                    assert torch.equal(v, exact[..., 2 * d :])
            else:
                assert 0 < delta < 0.05
            op.mode = "bf16"
            assert torch.equal(op(x), exact)
