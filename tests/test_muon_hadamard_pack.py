"""Check one-pass rotated forward with an independent scale and Philox oracle."""

import pytest
import torch

from benchmarks import muon_hadamard_pack as op
from benchmarks.direct_rotation import rotate_pair
from benchmarks.direct_scale_probe import projection as original
from benchmarks.eden_qkv_source import decode
from benchmarks.reference_ms_eden import fp4_rne, prepare_extended, scale_brackets
from benchmarks.reference_ms_eden_rng import uniforms

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


def rotate(x, mask, size):
    if not size:
        return x.float()
    signs = 1 - 2 * ((mask[:, None] >> torch.arange(16, device=x.device)) & 1)
    a = x.float() * signs.flatten()
    for i in range(size.bit_length() - 1):
        b, c = a.reshape(-1, 2, 1 << i).unbind(1)
        a = torch.stack((b + c, b - c), 1)
    return a.reshape_as(x) * size**-0.5


def oracle(x, outer, fit, key, stream):
    if fit == "46":
        blocks = x.view(-1, 16)

        def fit_at(level):
            s = (blocks.abs().amax(-1, keepdim=True) / (level * outer)).clamp(
                2**-6, 448
            ).to(torch.float8_e4m3fn).float() * outer
            v = fp4_rne(blocks * s.reciprocal()) * s
            return v, (v - blocks).square().sum(-1, keepdim=True)

        a, e = fit_at(6)
        b, f = fit_at(4)
        return torch.where(f < e, b, a).view_as(x)
    prep = prepare_extended(x)
    # Round after the same FP32 sum tree as the CuTe producer. A
    # generic torch.sum can cross a BF16 midpoint before rounding to E4M3.
    blocks = x.view(len(x), -1, 16)
    scale = ((blocks.abs().amax(-1) / 6).view(torch.int32) & ~((1 << 19) - 1)).view(
        torch.float32
    )
    z = blocks / torch.where(scale > 0, scale, 1.0)[..., None]

    def dot(a, b):
        parts = (a * b).unbind(-1)
        while len(parts) > 1:
            parts = [u + v for u, v in zip(parts[::2], parts[1::2], strict=True)]
        return parts[0]

    xy = dot(z, prep.values)
    sf = (scale * (dot(z, z) / xy.clamp_min(1e-30))).bfloat16().float()
    s = (sf / outer).clamp_max(448.0)

    if fit == "sr":
        u = torch.tensor(uniforms(key, s.numel(), stream), device=x.device).view_as(s)
        low, high, p = scale_brackets(s)
        scale = torch.where(u < p, high, low)
    else:
        scale = s.to(torch.float8_e4m3fn).float()
    return (prep.values * scale[..., None] * outer).view_as(x)


@pytest.mark.parametrize("size", [0, 16, 128])
@pytest.mark.parametrize("fit", ["eden", "sr", "46"])
def test_packed_values(size, fit):
    torch.manual_seed(613)
    key = (11632, 91832)
    mask = torch.randint(65536, (32,), device="cuda", dtype=torch.int32)
    x, w = [
        (torch.randn(rows, 512, device="cuda") * sigma).bfloat16()
        for rows, sigma in ((128, 1), (512, 0.02))
    ]
    for t in (x, w):
        t[0] = 0
        t[1] *= 2**-10
        t[2, ::16] = t[2, ::16] * 13
    got = op.pack(x, w, mask, torch.tensor(key, device="cuda"), size, fit)
    if fit == "46" and size == 16:
        old = rotate_pair(x, w, mask)
        for a, b in zip(got, old, strict=True):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    for i, t in enumerate((x, w)):
        outer = 2 ** (-7 - 3 * i)
        assert got[-1][i].item() == outer
        want = oracle(rotate(t, mask, size), outer, fit, key, i)
        val = decode(*got[2 * i : 2 * i + 2], outer).float()
        assert torch.equal(val, want), (
            (val != want).sum().item(),
            (val - want).abs().max().item(),
        )


@pytest.mark.parametrize("n", [512, 1536])
def test_compiled_backward(n):
    torch.manual_seed(98)
    x = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(n, 512, device="cuda", dtype=x.dtype) * 0.02).requires_grad_()
    dy = torch.randn(256, n, device="cuda", dtype=x.dtype)
    mask = torch.randint(65536, (32,), device="cuda", dtype=torch.int32)
    key = torch.tensor([982, 87], device="cuda")

    def layer(x, w, mask, key, fit):
        if fit == "base":
            return original(x, w, mode="base", reserve=False)
        return op.projection(x, w, mask, key, 128, fit)

    torch.compiler.reset()
    f = torch.compile(
        layer, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )
    state = torch.cuda.get_rng_state()
    for fit in ("base", "46", "eden", "sr"):
        torch.cuda.set_rng_state(state)
        y = f(x, w, mask, key, fit)
        g = torch.autograd.grad(y, (x, w), dy)
        if fit == "base":
            ref = g
            end = torch.cuda.get_rng_state()
        else:
            assert torch.equal(end, torch.cuda.get_rng_state())
            assert all(torch.equal(a, b) for a, b in zip(g, ref, strict=True))
            assert torch.equal(y, layer(x, w, mask, key, fit))
            assert torch.equal(y, layer(x, w, mask, key + 1, fit)) == (fit != "sr")


def test_key_replay_changes_forward_only():
    from benchmarks.train_muon_hadamard import schedule

    signs, keys, _ = schedule(711)
    assert len(torch.unique(keys.view(-1, 2), dim=0)) == keys.numel() // 2
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(512, 512, device="cuda", dtype=x.dtype) * 0.02
        signs, keys = signs.cuda(), keys.cuda()
        active = keys[0].clone()

        def forward(a, b):
            return op.projection(a, b, signs[1], active[1], 128, "sr")

        fn = torch.compile(
            forward, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
        for _ in range(3):
            fn(x, w)
        state = torch.cuda.get_rng_state()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            y = fn(x, w)
        results = []
        for i in (1, 2, 3000, 1):
            active.copy_(keys[i])
            graph.replay()
            assert torch.equal(y, forward(x, w))
            results.append(y.clone())
        assert torch.equal(results[0], results[-1])
        assert not torch.equal(results[0], results[1])
        assert torch.equal(state, torch.cuda.get_rng_state())
