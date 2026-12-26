"""The panel epilogue must round routed dX before adding the shared gradient."""

import pytest
import torch


@pytest.mark.parametrize("vector,lanes", [(4, 32), (8, 16)])
@pytest.mark.parametrize("panel,k", [(128, 4), (64, 8)])
def test_shared_dx_panel(panel, k, vector, lanes):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 required")
    from rtx.kernels.mxfp8_moe_token_reduce import compile_panel_reduce

    n, d, e, c, cs = 263, 384, 16, 133, 256
    rng = torch.Generator(device="cuda").manual_seed(741)
    inverse = torch.randperm(e * c, generator=rng, device="cuda")[: n * k].view(n, k)
    inverse[-1, 0] = -1
    ids = torch.zeros((e, c), dtype=torch.int64, device="cuda")
    weights = torch.randn((e, c), device="cuda", generator=rng)
    source = torch.randn(
        (e * cs, panel), device="cuda", generator=rng, dtype=torch.bfloat16
    )
    other = torch.randn((n, d), device="cuda", generator=rng, dtype=torch.bfloat16)
    original = other.clone()
    y = torch.empty_like(other)
    z = torch.empty_like(other)

    def run():
        for p in range(0, d, panel):
            sl = slice(p, p + panel)
            for fused, out in ((False, y), (True, z)):
                op = compile_panel_reduce(
                    n,
                    panel,
                    e,
                    c,
                    k,
                    cs,
                    d,
                    vector=vector,
                    lanes=lanes,
                    add_shared=fused,
                )
                op(
                    source,
                    ids,
                    inverse,
                    weights,
                    other[:, sl] if fused else source,
                    out[:, sl],
                    weights,
                )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()

    def check():
        result = torch.zeros((n, panel), device="cuda")
        for indices in inverse.unbind(1):
            loc = indices // c * cs + indices % c
            result += torch.where(indices[:, None] >= 0, source[loc], 0).float()
        raw = result.repeat(1, d // panel)
        assert torch.equal(y, raw.bfloat16())
        assert torch.equal(z, y + other)
        assert not torch.equal(z, (raw + other).bfloat16())

    check()
    assert torch.equal(other, original)
    other.neg_()
    source.mul_(0.5)
    graph.replay()
    check()


@pytest.mark.parametrize("i", [0, 1])
def test_same_precision_evidence(i):
    from benchmarks import report_situ_shared_dx as audit

    folder = audit.exp.ROOT
    data = audit.report.load(folder / f"joined{i}.json")
    live = audit.report.load(folder / f"live{i}.json")
    audit.check_steps(data, live)
    for container, key, wrong in (
        (data["history"]["publish"][15], 0, 42.0),
        (data["counts"]["publish"], "shared_dx", 3),
        (data["checks"][2]["validation"]["separate"], 0, 1.25),
        (data["ratios"], 0, 1.0),
        (data["orders"], 2, "ABABABAB"),
    ):
        previous = container[key]
        container[key] = wrong
        with pytest.raises(AssertionError):
            audit.check_steps(data, live)
        container[key] = previous


def test_shared_dx_matches_only_single_use_plain_add():
    import operator

    from benchmarks.situ_shared_dx import identify

    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    ops = torch.ops.rtx_experimental
    product = graph.call_function(ops.situ_product.default, (x,) * 6 + ("row_restore",))
    dense = graph.call_function(operator.getitem, (product, 0))
    panel = graph.call_function(
        ops.situ_panel_project.default, (x,) * 8 + (128, True, False)
    )
    add = graph.call_function(torch.ops.aten.add.Tensor, (dense, panel))
    for node in (dense, panel, add):
        node.meta["val"] = torch.empty(
            (32768, 768), device="meta", dtype=torch.bfloat16
        )
    assert identify(add) == (dense, panel)
    add.kwargs = {"alpha": 0.5}
    assert identify(add) is None
    add.kwargs = {}
    panel.kwargs = {"wide_down": True}
    assert identify(add) is None
    panel.kwargs = {}
    graph.output((panel, add))
    assert identify(add) is None
