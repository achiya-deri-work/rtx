import pytest
import torch

from benchmarks.eden_qkv_source import OPERANDS, QKV, ROLES, decode, replace_forward
from benchmarks.train_eden_projection import Projection


def test_codes_and_block_layout():
    q = torch.arange(8, dtype=torch.uint8).mul(17).add(128).repeat(256, 16)
    s = (torch.arange(256 * 16) % 15 + 1).float().view(256, 16)
    grid = s.to(torch.float8_e4m3fn)
    got = decode(q, grid, 0.25)
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    vals = torch.stack((levels, -levels), 1).flatten()
    row = torch.arange(256)[:, None]
    block = torch.arange(16)[None, :]
    i = (
        (row // 128 * 2 + block // 8) * 1024
        + block // 4 % 2 * 512
        + row % 32 * 16
        + row // 32 % 4 * 4
        + block % 4
    )
    expected = s.flatten()[i].unsqueeze(-1) * vals / 4
    torch.testing.assert_close(got.float(), expected.flatten(1), atol=0, rtol=0)


@pytest.mark.parametrize("arm", ROLES)
def test_slices(arm):
    orig = torch.zeros(2, 12)
    y = replace_forward(arm, torch.eye(2), torch.ones(12, 2), orig)
    for name, t in zip("qkv", y.chunk(3, -1), strict=True):
        assert torch.all(t == int(arm != "native" and name in arm))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
def test_real_inputs_and_derivatives():
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    d = 768
    layer = torch.nn.Linear(d, 3 * d, bias=False, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(2, 256, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn(2, 256, 3 * d, device="cuda", dtype=torch.bfloat16)

    def test(model):
        op = torch.compile(
            model, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
        torch.manual_seed(71)
        y = op(x)
        grads = torch.autograd.grad(y, (x, layer.weight), dy)
        return y.detach(), grads, torch.cuda.get_rng_state()

    native, grads, state = test(Projection(layer, "fixed", True))
    for arm in (*OPERANDS, "q", "kv", "qkv"):
        m = QKV(layer, "fixed", True, arm=arm)
        y, g, s = test(m)
        assert torch.equal(state, s)
        for a, b in zip(g, grads, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        assert torch.equal(y, m(x).detach())
        m.eval()
        m.mode = "bf16"
        assert torch.equal(m(x), layer(x))
        m.mode = "fixed"
        assert torch.equal(m(x), y)
        if arm == "decoded":
            err = (native.float() - y.float()).norm() / native.float().norm()
            print("decoded relative error", err.item())
            assert err < 0.0005
        elif arm in ("x", "w"):
            diff = (native.float() - y.float()).norm() / native.float().norm()
            assert 0.05 < diff < 0.11
        elif arm == "xw":
            assert torch.equal(y, layer(x))
        else:
            for name, v, a, b in zip(
                "qkv",
                y.chunk(3, -1),
                native.chunk(3, -1),
                layer(x).chunk(3, -1),
                strict=True,
            ):
                assert torch.equal(v, b if name in arm else a)
