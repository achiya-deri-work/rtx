"""Packed projection gradients must match the unfused H128 decoder, including RNG."""

import pytest
import torch

from benchmarks import situ_h128_rotary as fast
from rtx.models.decoder import RotaryEmbedding


@pytest.fixture
def sm120():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("Requires SM120")
    torch.manual_seed(713)
    with torch.cuda.stream(torch.cuda.Stream()):
        yield


def inputs(width, batch):
    def rand(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device="cuda")

    x = rand(batch * 512, width)
    w = rand(3 * width, width) * 0.02
    norm = rand(2, 64)
    c, s = RotaryEmbedding(64, 512, theta=1e4, device="cuda").values(512)
    grads = [rand(batch, 512, width // 64, 64) for _ in range(3)]
    return x, w, norm, c, s, grads


@pytest.mark.parametrize("width", [768, 1024])
@pytest.mark.parametrize("batch", [2, 64, 128])
@pytest.mark.parametrize("tiles", [1, 2, 4])
def test_packed_gradients(sm120, width, batch, tiles):
    x, w, norm, c, s, grads = inputs(width, batch)
    proj = torch.randn((batch, 512, 3 * width), dtype=x.dtype, device=x.device)
    draws = torch.rand(proj.numel() // 8, device=x.device)

    def call():
        return fast.axes(proj, norm, c, s, *grads, draws, x, w, tiles)

    call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        actual = call()
    for _ in range(2):
        graph.replay()
        dy, part = fast.rotary.rope.backward(proj, norm, c, s, *grads, 8)
        target = fast.direct._direct_axes(dy.flatten(0, 1), draws, [x, w])
        for i, (a, b) in enumerate(zip(actual, [*target, part], strict=True)):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), i
        proj[::2].zero_()
        norm[0, ::3].zero_()
        for grad in grads:
            grad[:, ::4].zero_()
        draws.uniform_()


@pytest.mark.parametrize("width", [768, 1024])
@pytest.mark.parametrize("tiles", [1, 2, 4])
def test_whole_pair(sm120, width, tiles):
    x, w, norm, c, s, grads = inputs(width, 4)
    leaves = tuple(t.requires_grad_() for t in (x, w, norm))

    def run(fused):
        torch.cuda.manual_seed(712)
        if fused:
            y = fast.DirectPair.apply(
                x,
                w,
                norm,
                c,
                s,
                ("plain", "k256", "plain", "dw_first")
                + ((tiles,) if tiles > 1 else ()),
            )
        else:
            proj = fast.direct.direct_projection(
                x, w, fwd="plain", dx="k256", dw="plain", parallel="dw_first"
            )
            y = fast.rotary.rope.Pair.apply(proj.view(4, 512, -1), norm, c, s, 8)
        return (*y, *torch.autograd.grad(y, leaves, grads), torch.cuda.get_rng_state())

    for a, b in zip(run(False), run(True), strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("tiles", [2, 4])
def test_two_streams_signed_zero(sm120, tiles):
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    outputs = []
    for i, stream in enumerate(streams):
        with torch.cuda.stream(stream):
            x, w, norm, c, s, grads = inputs(768, 2)
            proj = torch.randn((2, 512, 2304), dtype=x.dtype, device=x.device)
            grads[i][::2].fill_(-0.0)
            grads[2][:, 1::2].fill_(2.0**-90)
            draws = torch.rand(proj.numel() // 8, device=x.device)
            ref = fast.axes(proj, norm, c, s, *grads, draws, x, w)
            actual = fast.axes(proj, norm, c, s, *grads, draws, x, w, tiles)
            outputs.append((ref, actual))
    for stream in streams:
        torch.cuda.current_stream().wait_stream(stream)
    for ref, actual in outputs:
        for a, b in zip(ref, actual, strict=True):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    torch.cuda.current_stream().synchronize()


@pytest.mark.parametrize("batch", [64, 128])
@pytest.mark.parametrize("mx", [False, True])
def test_rotary_forward_panels_preserve_adjoint(sm120, batch, mx):
    from benchmarks.situ_rotary_panels import MXPair
    from benchmarks.tail_thorough import mx_linear
    from rtx import mxfp8_linear

    x, w, norm, c, s, grads = inputs(768, batch)
    x[::23].zero_()
    norm[1, ::9].fill_(-0.0)
    leaves = tuple(t.requires_grad_() for t in (x, w, norm))
    small = batch == 64
    rows = 16384 if small else 8192
    if mx:
        f, b = mx_linear(
            {
                "idx": 1,
                "f": "n2" if small else "n4",
                "dx": "n2",
                "dw": "n2",
                "stream": "dual_stream",
            },
            batch * 512,
            2304,
            768,
        )

    def run(panel):
        torch.cuda.manual_seed(712)
        if mx and panel:
            outputs = MXPair.apply(x, w, norm, c, s, (rows, "n1" if small else "n2"), b)
        elif mx:
            proj = mxfp8_linear(
                x, w, autotune=False, dynamic_config=f, backward_config=b
            )
            outputs = fast.rotary.rope.Pair.apply(
                proj.view(batch, 512, -1), norm, c, s, 8
            )
        else:
            tile = (
                (rows, "k256_full_n") if panel else ("plain" if small else "k256_split")
            )
            outputs = fast.DirectPair.apply(
                x, w, norm, c, s, (tile, "k256", "plain", "dw_first", 2 if small else 4)
            )
        return (
            *outputs,
            *torch.autograd.grad(outputs, leaves, grads),
            torch.cuda.get_rng_state(),
        )

    for expected, actual in zip(run(False), run(True), strict=True):
        assert expected.stride() == actual.stride()
        assert torch.equal(expected.view(torch.uint8), actual.view(torch.uint8))
