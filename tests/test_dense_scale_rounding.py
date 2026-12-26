"""A single Inductor seed supplies the original logical uniforms, including replay."""

import operator

import pytest
import torch
from torch._inductor import inductor_prims as prims
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

from rtx.autotune.situ_eden import _search_space
from rtx.experimental_dense_inductor import DenseScaleRounding, _axes, _pair
from rtx.experimental_direct_projection import _direct_axes, direct_projection
from rtx.experimental_situ_eden import _join_pair, situ_eden

torch215 = torch.__version__.split(".")[:2] == ["2", "15"]
gpu = pytest.mark.skipif(
    not torch215
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (12, 0),
    reason="Torch 2.15 and SM120 required",
)


def test_cache_key():
    assert (
        DenseScaleRounding(projection_zero_safe=True).uuid()
        != DenseScaleRounding().uuid()
    )
    with pytest.raises(ValueError, match="projection_zero_safe"):
        DenseScaleRounding(projection_zero_safe=1)
    assert (
        len(
            {
                DenseScaleRounding(situ=s, projections=p).uuid()
                for s in (True, False)
                for p in (True, False)
            }
        )
        == 4
    )


@pytest.mark.skipif(not torch215, reason="Inductor 2.15")
@pytest.mark.parametrize(
    "change",
    [
        "none",
        "reused",
        "reordered",
        "offset",
        "seed",
        "other_gpu",
        "dtype",
        "bad_sizes",
        "stride",
        "mode",
    ],
)
def test_pattern(monkeypatch, change):
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda d: (10, 0) if change == "other_gpu" else (12, 0),
    )
    g = torch.fx.Graph()
    mode = FakeTensorMode()

    def val(node, shape, dtype=torch.float32):
        node.meta["val"] = FakeTensor(
            mode, torch.empty(shape, device="meta", dtype=dtype), torch.device("cuda:0")
        )
        return node

    def draw(length, idx):
        lookup = g.call_function(prims.lookup_seed, (seeds, idx))
        rand = val(
            g.call_function(
                prims.random,
                ([length], lookup, "randn" if change == "mode" else "rand"),
            ),
            (length,),
            torch.float16 if change == "dtype" else torch.float32,
        )
        if change == "seed":
            out.append(lookup)
        return rand

    out = []
    y = val(g.placeholder("y"), (512, 512), torch.bfloat16)
    q = val(g.placeholder("q"), (512, 256), torch.uint8)
    t = val(g.placeholder("t"), (512, 32), torch.bfloat16)
    seeds = g.call_function(prims.seeds, (4, torch.device("cuda:0")))
    sl = g.call_function(
        torch.ops.aten.slice.Tensor,
        (
            draw(256 + 512 * 64, 0),
            0,
            255 if change == "offset" else 256,
            2**63 - 1,
            2 if change == "stride" else 1,
        ),
    )
    proj = g.call_function(_direct_axes._opoverload, (y, sl, []))
    out.append(proj)
    n = 512 * 32
    sizes = [512, n, n, n, n + int(change == "bad_sizes")]
    rand = draw(sum(sizes), 2)
    split = g.call_function(torch.ops.aten.split_with_sizes.default, (rand, sizes))
    sign = val(g.call_function(operator.getitem, (split, 0)), (512,))

    def side(i):
        part = g.call_function(operator.getitem, (split, i))
        view = val(
            g.call_function(torch.ops.aten.view.default, (part, [512, 32])), (512, 32)
        )
        return [q, q, q, sign, t, q, view]

    for kind, i, j in (("projection", 2, 1), ("gate_up", 3, 4)):
        a, b = side(i), side(j)
        if change == "reordered" and i == 3:
            a, b = b, a
        if change == "reused":
            out.append(a[-1])
        out.append(
            g.call_function(
                _join_pair._opoverload,
                (a, b, 1, kind, "32x16", "32x16", 0, False, "64x32x128"),
            )
        )
    if change == "reused":
        out.append(sl)
    g.output(tuple(out))
    rewrite = DenseScaleRounding()
    rewrite(g)
    g.lint()
    assert (proj.target == _axes._opoverload) == (
        change in ("none", "bad_sizes", "reordered")
    )
    paired = [v for v in g.nodes if v.target == _pair._opoverload]
    if change in ("none", "offset", "stride"):
        assert [v.args[3:6] for v in paired] == [
            (2, 512 + n, 512),
            (2, 512 + 2 * n, 512 + 3 * n),
        ]
        assert list(rand.args[0]) == [512]
    else:
        assert not paired and list(rand.args[0]) == [sum(sizes)]


@gpu
@pytest.mark.parametrize("prepack", [True, False])
@pytest.mark.parametrize("guard", [True, False])
def test_replay(prepack, guard):
    initial, _, update = _search_space(512, 512, 768, 512, 170, True, rotation_size=16)
    plan = update(initial, "bundle", "evict64")

    def layer(x, g, w, o):
        h = situ_eden(x, g, w, schedule=plan, rotation_size=16)
        return direct_projection(h, o, prepack=prepack)

    with torch.cuda.stream(torch.cuda.Stream()):
        args = [
            torch.randn(*shape, device="cuda", dtype=torch.bfloat16).requires_grad_()
            for shape in [(512, 512), (1536, 512), (512, 768), (1536, 512)]
        ]
        dy = torch.randn(512, 1536, device="cuda", dtype=torch.bfloat16)
        graphs = []
        for enabled in (False, True):
            torch.compiler.reset()
            if enabled and guard:
                plan = update(initial, "bundle", "corrected")
            rewrite = DenseScaleRounding(
                situ=enabled,
                projections=enabled,
                projection_zero_safe=guard and enabled,
            )
            fn = torch.compile(
                layer,
                fullgraph=True,
                dynamic=False,
                options={
                    "post_grad_custom_pre_pass": rewrite,
                    "fx_graph_cache": False,
                    "triton.cudagraphs": False,
                },
            )
            for _ in range(2):
                torch.autograd.grad(fn(*args), args, dy)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                y = fn(*args)
                grads = torch.autograd.grad(y, args, dy)
            assert (
                rewrite.counts["situ"] == rewrite.counts["projections"] == int(enabled)
            )
            graphs.append((graph, (y, *grads)))
        for i in range(3):
            torch.manual_seed(718 + i)
            with torch.no_grad():
                for a in args:
                    a.normal_(std=1.0 if a is args[0] else 0.02)
                dy.normal_(std=0.01)
                if i == 1:
                    args[0][::5].zero_()
                    dy[::7].zero_()
            state = torch.cuda.get_rng_state()
            graphs[0][0].replay()
            after = torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(state)
            graphs[1][0].replay()
            assert torch.equal(after, torch.cuda.get_rng_state()) and not torch.equal(
                state, after
            )
            for ref, got in zip(graphs[0][1], graphs[1][1], strict=True):
                assert torch.isfinite(ref).all()
                assert torch.equal(ref.view(torch.uint8), got.view(torch.uint8))


@gpu
def test_adjacent_random_sites():
    def pack(y):
        before = torch.rand(100, device=y.device)
        draws = torch.rand(y.numel() // 8 + 256, device=y.device)
        result = _direct_axes(y, draws[256:], [])
        after = torch.rand(512, device=y.device)
        return (before, *result, after)

    with torch.cuda.stream(torch.cuda.Stream()), torch.no_grad():
        y = torch.randn(512, 1536, dtype=torch.bfloat16, device="cuda")
        key = torch.randint(0, 2**62, (3,), dtype=torch.int64, device=y.device)
        torch.library.opcheck(_axes, (y, key, 1, []))
        torch.library.opcheck(_axes, (y, key, 1, [], True))
        runs = []
        for enabled in (False, True):
            torch.compiler.reset()
            rewrite = DenseScaleRounding(projections=enabled)
            fn = torch.compile(
                pack,
                fullgraph=True,
                dynamic=False,
                options={
                    "post_grad_custom_pre_pass": rewrite,
                    "fx_graph_cache": False,
                    "triton.cudagraphs": False,
                },
            )
            fn(y)
            torch.manual_seed(857)
            runs.append((*fn(y), torch.cuda.get_rng_state()))
            assert rewrite.counts["projections"] == int(enabled)
        for a, b in zip(*runs, strict=True):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@gpu
def test_signed_zero_gradient_bits():
    from rtx.experimental_situ_eden import _dual_peaks

    torch.manual_seed(309)
    y = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
    y[::4].zero_()
    y[1::4, ::2] = -0.0
    y[2::4, ::4] = 2.0**-127
    y[3::4, ::4] = -(2.0**-89)
    a, b = torch.rand(2, 128, device="cuda")
    seeds = torch.randint(0, 2**62, (2,), dtype=torch.int64, device=y.device)
    for fn, args in ((_dual_peaks, (y, a, b)), (_axes, (y, seeds, 0, []))):
        for ref, got in zip(fn(*args), fn(*args, True), strict=True):
            assert torch.equal(ref.view(torch.uint8), got.view(torch.uint8))
