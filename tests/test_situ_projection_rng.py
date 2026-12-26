"""Only rewrite the exact Inductor slice and preserve other RNG consumers."""

import pytest
import torch
from torch._inductor import config
from torch._inductor import inductor_prims as prims

from benchmarks.situ_projection_rng import ProjectionSeeds, direct, rotary
from rtx.models.decoder import RotaryEmbedding


def trace(
    offset=256, mode="rand", shared=False, tail=2**63 - 1, size=512 * 768 // 8 + 256
):
    g = torch.fx.Graph()
    x, w = g.placeholder("x"), g.placeholder("w")
    x.meta["val"] = torch.empty(512, 768, device="meta", dtype=torch.bfloat16)
    seeds = g.call_function(prims.seeds, (4, torch.device("cuda:0")))
    lookup = g.call_function(prims.lookup_seed, (seeds, 2))
    values = g.call_function(prims.random, ([size], lookup, mode))
    sl = g.call_function(torch.ops.aten.slice.Tensor, (values, 0, offset, tail))
    out = g.call_function(
        torch.ops.rtx_experimental.direct_axes.default, (x, sl, [x, w])
    )
    g.output((out, sl) if shared else out)
    transform = ProjectionSeeds()
    transform(g)
    g.lint()
    return g, transform.counts, out, seeds


def test_seed_only_fusion():
    g, counts, out, seeds = trace()
    assert counts == {"o": 1, "bytes": (512 * 768 // 8 + 256) * 4}
    assert out.target == torch.ops.rtx_study.projection_seed.default
    assert out.args[1:] == (seeds, 2, 0)
    assert not any(n.target in (prims.lookup_seed, prims.random) for n in g.nodes)


@pytest.mark.parametrize(
    "kw",
    [{"offset": 0}, {"mode": "randn"}, {"shared": True}, {"tail": 512}, {"size": 4096}],
)
def test_unsupported_random_reads_survive(kw):
    _, counts, out, _ = trace(**kw)
    assert not counts
    assert out.target == torch.ops.rtx_experimental.direct_axes.default


def operands(m, tiles, d):
    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    b = m // 512
    x = rand(m, d)
    if tiles:
        c, s = RotaryEmbedding(64, 512, theta=1e4, device="cuda").values(512)
        return [
            rand(b, 512, 3 * d),
            rand(2, 64),
            c,
            s,
            *[rand(b, 512, d // 64, 64) for _ in range(3)],
            x,
            rand(3 * d, d),
        ]
    return [rand(m, d), x, rand(d, d)]


def pack(args, tiles):
    y = args[0]
    left = torch.rand(128, device=y.device)
    draws = torch.rand(y.numel() // 8 + 256, device=y.device)
    if tiles:
        outputs = rotary.axes(*args[:-2], draws[256:], *args[-2:], tiles)
    else:
        outputs = direct._direct_axes(y, draws[256:], args[-2:])
    right = torch.rand(128, device=y.device)
    return left, *outputs, right


@pytest.mark.parametrize(
    "tiles,width", [(0, 512), (0, 768), (2, 768), (4, 768), (0, 1024), (1, 1024)]
)
def test_compiled_seeded_pack(tiles, width):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("Requires SM120")
    with torch.cuda.stream(torch.cuda.Stream()), torch.no_grad():
        args = operands(2048, tiles, width)
        graphs = []
        for enabled in (False, True):
            transform = ProjectionSeeds(roles=("qkv", "o") if enabled else ())
            torch._dynamo.reset()
            with config.patch(
                post_grad_custom_pre_pass=transform, fx_graph_cache=False
            ):
                fn = torch.compile(
                    pack,
                    fullgraph=True,
                    dynamic=False,
                    options={"triton.cudagraphs": False},
                )
                fn(args, tiles)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    result = fn(args, tiles)
                graphs.append((graph, result))
                assert transform.counts["qkv" if tiles else "o"] == int(enabled)
        for i in range(3):
            args[0].normal_()
            if i == 1:
                args[0].zero_()
                if tiles:
                    for t in args[4:7]:
                        t.zero_()
            if i == 2 and tiles:
                for t in args[4:7]:
                    t.normal_()
            start = torch.cuda.get_rng_state()
            graphs[0][0].replay()
            expected_state = torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(start)
            graphs[1][0].replay()
            assert torch.equal(expected_state, torch.cuda.get_rng_state())
            assert not torch.equal(start, expected_state)
            for idx, (ref, actual) in enumerate(
                zip(graphs[0][1], graphs[1][1], strict=True)
            ):
                assert ref.shape == actual.shape and ref.dtype == actual.dtype
                assert torch.equal(ref.view(torch.uint8), actual.view(torch.uint8)), idx
