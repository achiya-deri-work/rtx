"""Reproduce the full Torch 2.15 Philox stream and both scale grids on SM120."""

import pytest
import torch
from cutlass import Int32, cute

from benchmarks import situ_axis_rng as rng
from benchmarks import situ_axis_tiles as tiles
from benchmarks import situ_down_save as control
from benchmarks.compare_situ_axis_tiles import graphs
from benchmarks.situ_forward_save import finish
from rtx.experimental_situ_eden import _gradient_peaks
from rtx.experimental_situ_moe import _scatter_dy
from rtx.kernels.mxfp8_saved import launch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


class Draw:
    @cute.jit
    def __call__(self, key, args, count: Int32, unused: Int32, stream):
        self.kernel(key, args[0]).launch(
            grid=(count // 128, 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, key, out):
        i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        out[i] = rng.uniform(key, i)


def equal(left, right):
    for a, b in zip(left, right, strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.equal(
            a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
        )


@pytest.mark.parametrize("n", [4096, 8192])
def test_scales(n):
    torch.manual_seed(711)
    d = 512
    m = n * 4
    c = m // 32
    x = torch.randn(n, d, device="cuda", dtype=torch.bfloat16)
    x[::17] = 0
    x[::11, 1:10] = 1e-7
    x[1::7, 1:10] = 23
    ids = torch.stack([torch.randperm(n, device=x.device) for _ in range(4)])
    inv = (
        ids.argsort(1) + n * torch.arange(4, device=x.device)[:, None]
    ).T.contiguous()
    ids = ids.view(32, c)
    index = ids.flatten().int()
    r = torch.ones(m, device=x.device)
    a, b, p = m * 32, n * 32, m * 16
    count = 512 + a + b + 2 * p
    dy = torch.randn(n, d, device=x.device)
    dy[::8] = 0
    _, tr, g = _scatter_dy(dy, inv, True)
    tx = torch.rand(m, 16, device=x.device, dtype=x.dtype)
    tw = torch.rand(32 * 256, c // 16, device=x.device, dtype=x.dtype)
    tx[::9] = 0
    tw[::17] = 0
    peak = _gradient_peaks(tx, tw)
    fg = torch.full((1,), 1 / 1024, device=x.device)
    fx = torch.full((1,), 1 / 128, device=x.device)
    extra = [x, ids, r[:n]]

    @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    def draw():
        return torch.rand(count, device=x.device)

    draw()
    for seed in (0, 24, 713):
        torch.manual_seed(seed)
        u = draw()
        expected = torch.cuda.get_rng_state()
        torch.manual_seed(seed)
        key = rng.draw_key(x)
        assert torch.equal(torch.cuda.get_rng_state(), expected)
        result = torch.empty_like(u)
        launch(Draw(), count, 1, key, result)
        assert torch.equal(result, u)
        _, rw, rx, ux, uw = u.split((512, a, b, p, p))
        equal(
            control.direct(g, index, r, tr, inv, rx, rw, 32),
            rng.down(g, index, r, tr, inv, key),
        )
        gold = finish(tx, tw, peak, ux, uw, fg, fx, extra, True)
        for cols, reverse, interleave in [
            (32, False, True),
            (64, True, False),
            (64, False, False),
        ]:
            equal(
                gold,
                tiles.finish(
                    tx,
                    tw,
                    peak,
                    key,
                    key,
                    fg,
                    fx,
                    extra,
                    True,
                    cols,
                    reverse,
                    interleave,
                    True,
                ),
            )


def test_graph_replays():
    with torch.cuda.stream(torch.cuda.Stream()):
        arms = ["third", "x64+pairsx+rng"]
        live, keep = graphs(0, arms, False)
        ref = []
        for name in arms:
            torch.manual_seed(884)
            f, b, y, grads = live[name]
            for i in range(3):
                f.replay()
                b.replay()
                if name == "third":
                    ref.append(
                        ([u.clone() for u in (y, *grads)], torch.cuda.get_rng_state())
                    )
                else:
                    equal(ref[i][0], (y, *grads))
                    assert torch.equal(ref[i][1], torch.cuda.get_rng_state())
        assert not torch.equal(ref[0][0][1], ref[1][0][1])
        del keep
