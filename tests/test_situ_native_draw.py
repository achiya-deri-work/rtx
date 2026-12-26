"""Verify CUDA rand grid, offset, sign draws, neighbors and graph replay."""

import pytest
import torch

from benchmarks.situ_native_draw import DebugDraw, draw, prepare, thread_count
from rtx.kernels.mxfp8_saved import launch


@pytest.mark.parametrize(
    "n,prefix",
    [
        (512, 512),
        (65536 + 256, 0),
        (8192 * 512 // 8 + 256, 0),
        (8192 * 384 + 512, 512),
        (32768 * 384 + 512, 512),
    ],
)
def test_native_grid(n, prefix):
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (12, 0)
        or not str(torch.__version__).startswith("2.15.0+cu132")
    ):
        pytest.skip("Requires the Torch 2.15 cu132 SM120 study environment")
    prepare()
    with torch.random.fork_rng(), torch.cuda.stream(torch.cuda.Stream()):
        device = torch.device("cuda:0")
        op = DebugDraw(thread_count(device, n))

        def run(native):
            first = torch.rand(37, device=device)
            if native:
                state = draw(n, prefix, device)
                out = torch.empty(n, device=device)
                launch(op, n, 1, state[prefix:].view(torch.int32), out)
                signs = state[:prefix]
            else:
                out = torch.rand(n, device=device)
                signs = out[:prefix]
            return first, out, signs, torch.rand(99, device=device)

        graphs = []
        for native in (False, True):
            run(native)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                result = run(native)
            graphs.append((g, result))
        for offset in (0, 128, 4 * (2**32 - 2), 2**39 + 16):
            torch.cuda.manual_seed(0xF12345679872341A)
            torch.cuda._set_rng_state_offset(offset)
            start = torch.cuda.get_rng_state()
            graphs[0][0].replay()
            end = torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(start)
            graphs[1][0].replay()
            assert torch.equal(torch.cuda.get_rng_state(), end)
            for a, b in zip(graphs[0][1], graphs[1][1], strict=True):
                assert torch.equal(a, b), (offset, (a != b).sum(), a[:5], b[:5])


@pytest.mark.parametrize(
    "change",
    ["none", "dtype", "offset", "width", "length", "shared", "different_distribution"],
)
def test_native_draw_rewrite(change):
    from torch._subclasses.fake_tensor import FakeTensorMode

    from benchmarks.d512_native_rng import NativeDraws

    g = torch.fx.Graph()
    with FakeTensorMode():
        m = 4096
        d = 768 if change == "width" else 512
        n = m * d // 8 + 256 + int(change == "length")
        x = g.placeholder("x")
        w = g.placeholder("w")
        x.meta["val"] = torch.empty((m, d), device="cuda", dtype=torch.bfloat16)
        op = (
            torch.ops.aten.randn.default
            if change == "different_distribution"
            else torch.ops.aten.rand.default
        )
        rand = g.call_function(op, ([n],), {"device": torch.device("cuda")})
        rand.meta["val"] = torch.empty(
            n,
            device="cuda",
            dtype=torch.float16 if change == "dtype" else torch.float32,
        )
        view = g.call_function(
            torch.ops.aten.slice.Tensor,
            (rand, 0, 0 if change == "offset" else 256, 2**63 - 1),
        )
        axes = g.call_function(
            torch.ops.rtx_experimental.direct_axes.default, (x, view, [x, w])
        )
        g.output((axes, rand) if change == "shared" else axes)
        rewrite = NativeDraws()
        rewrite(g)
        g.lint()
        if change == "none":
            assert rewrite.counts == {"o": 1, "bytes": 4 * (n - 4)}
            assert rand.target == torch.ops.rtx_study.native_draw.default
            assert rand.meta["val"].shape == (4,)
            assert axes.args[1] is rand
        else:
            assert not rewrite.counts and rand.target == op


@torch.no_grad()
def test_native_rotary_activations():
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (12, 0)
        or not str(torch.__version__).startswith("2.15.0+cu132")
    ):
        pytest.skip("Requires the Torch 2.15 cu132 SM120 study environment")
    from benchmarks import d512_rotary as rot
    from benchmarks import tune_tail_thorough as tuning
    from benchmarks.d512_native_rng import projection

    prepare()
    with torch.random.fork_rng(), torch.cuda.stream(torch.cuda.Stream()):
        m = 8192
        (x, g, w), _, _ = tuning.inputs("nv", "qkv", m, 512, 1280, 111)
        (_, inv, *_) = rot.dw.pre._produce(x, g, w, "nv", False)
        (proj, norm), cs, dy = tuning.inputs("nv", "rope", m, 512, 1280, 112)
        n = proj.numel() // 8 + 256

        def f(native):
            if native:
                return projection(
                    [x, w, proj, g, inv, norm, *cs, *dy], draw(n, 0, x.device), "rotary"
                )
            return rot.axes(
                x, g, inv, w, proj, norm, *cs, *dy, torch.rand(n, device=x.device)[256:]
            )

        graphs = []
        for flag in (False, True):
            f(flag)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                result = f(flag)
            graphs.append((graph, result))
        for i in range(3):
            for tensor in dy:
                tensor.normal_()
                if i == 1:
                    tensor[::2].zero_()
            init = torch.cuda.get_rng_state()
            graphs[0][0].replay()
            end = torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(init)
            graphs[1][0].replay()
            assert torch.equal(torch.cuda.get_rng_state(), end)
            for a, b in zip(graphs[0][1], graphs[1][1], strict=True):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
