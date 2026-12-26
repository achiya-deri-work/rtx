import pytest
import torch

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


@gpu
def test_neighbors():
    from benchmarks.eden_neighbor import ARMS, neighbor
    from benchmarks.eden_qkv_source import decode
    from rtx.experimental_eden_projection import _pack_pair

    torch.manual_seed(183)
    for d in (128, 768):
        x = torch.randn(256, d, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(3 * d, d, device="cuda", dtype=x.dtype) * 0.02
        for t in (x, w):
            t[:3] = 0
            t[3, ::16] = 100
            t[4] *= 1e-4
        base = _pack_pair(x, w, x.new_empty(0, dtype=torch.float32), True)
        if d == 128:
            torch.library.opcheck(neighbor, (x, w, "both3"))
        for mode in ARMS:
            pack = neighbor(x, w, mode)
            assert torch.equal(base[-1], pack[-1])
            for i, t in enumerate((x, w)):

                def decoded_error(data, i=i, t=t):
                    decoded = decode(*data[2 * i : 2 * i + 2], data[-1][i])
                    return (t.float() - decoded.float()).view(-1, 16).square().sum(-1)

                a, b = decoded_error(base), decoded_error(pack)
                if i == 0 and mode.startswith("w"):
                    for p, q in zip(base[:2], pack[:2], strict=True):
                        assert torch.equal(p.view(torch.uint8), q.view(torch.uint8))
                    continue
                assert (b <= a + 1e-6 * a).all()
                assert (b < a).sum() > 0.05 * b.numel()


@gpu
def test_neighbors_fullgraph():
    from benchmarks.eden_neighbor import intervention, neighbor
    from benchmarks.eden_qkv_source import decode
    from rtx.experimental_eden_projection import eden_projection

    torch.manual_seed(71)
    x = torch.randn(512, 768, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(2304, 768, device="cuda", dtype=x.dtype) * 0.02).requires_grad_()
    dy = torch.randn(512, 2304, device="cuda", dtype=x.dtype)

    def fn(a, b):
        return eden_projection(a, b, packing="fixed", k128=True, joint_dy=True)

    for mode in ("w6", "both3"):
        with intervention(mode):
            f = torch.compile(
                fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
            )
            a = f(x, w)
            assert torch.equal(a, fn(x, w))
            qx, sx, qw, sw, factors = neighbor(x.detach(), w.detach(), mode)
            predicted = (
                decode(qx, sx, factors[0]).float()
                @ decode(qw, sw, factors[1]).float().T
            )
            assert (
                a.float() - predicted.bfloat16().float()
            ).norm() < 0.0005 * predicted.norm()
            g = torch.autograd.grad(a, (x, w), dy)
            for value, ref in zip(
                g, (dy.float() @ w.float(), dy.float().T @ x.float()), strict=True
            ):
                assert (value - ref).norm() / ref.norm() < 0.35
        assert not torch.equal(a, fn(x, w))
