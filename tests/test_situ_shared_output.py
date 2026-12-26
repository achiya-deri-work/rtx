"""Shared output adds in FP32, then rounds once to BF16."""

import pytest
import torch


@pytest.mark.parametrize("vector,lanes", [(4, 32), (8, 16)])
@pytest.mark.parametrize("panel,k", [(128, 4), (64, 8)])
def test_weighted_panel(panel, k, vector, lanes):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 required")
    from rtx.kernels.mxfp8_moe_token_reduce import compile_panel_reduce

    n, d, e, c, cs = 263, 384, 16, 133, 256
    gen = torch.Generator(device="cuda").manual_seed(444)
    inverse = torch.randperm(e * c, device="cuda", generator=gen)[: n * k].view(n, k)
    inverse[-1, :] = -1
    ids = torch.zeros((e, c), device="cuda", dtype=torch.int64)
    weights = torch.randn((e, c), device="cuda", generator=gen)
    source = torch.randn(
        (e * cs, panel), device="cuda", dtype=torch.bfloat16, generator=gen
    )
    dense = torch.randn((n, d), device="cuda", dtype=torch.bfloat16, generator=gen)
    before = dense.clone()
    result = torch.empty_like(dense)
    residual = torch.randn((n, d), device="cuda", dtype=torch.bfloat16, generator=gen)
    final = torch.empty_like(residual)
    ref = torch.empty_like(dense, dtype=torch.float32)
    ops = [
        compile_panel_reduce(
            n, panel, e, c, k, cs, d, True, vector=vector, lanes=lanes, add_shared=extra
        )
        for extra in (False, True)
    ]
    fused = compile_panel_reduce(
        n,
        panel,
        e,
        c,
        k,
        cs,
        d,
        True,
        vector=vector,
        lanes=lanes,
        add_shared=True,
        add_residual=True,
    )

    def run():
        for j in range(0, d, panel):
            sl = slice(j, j + panel)
            ops[0](source, ids, inverse, weights, source, ref[:, sl], weights)
            ops[1](source, ids, inverse, weights, dense[:, sl], result[:, sl], weights)
            fused(
                source,
                ids,
                inverse,
                weights,
                dense[:, sl],
                final[:, sl],
                residual[:, sl],
            )

    def check():
        assert torch.equal(result, (ref + dense.float()).bfloat16())
        assert not torch.equal(result, ref.bfloat16() + dense)
        assert torch.equal(result[-1], dense[-1])
        assert torch.equal(final, (residual.float() + (ref + dense.float())).bfloat16())
        assert not torch.equal(final, residual + result)

    run()
    check()
    assert torch.equal(dense, before)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    dense.neg_()
    residual.mul_(0.25)
    weights.mul_(0.75)
    inverse[0].fill_(-1)
    graph.replay()
    check()
    assert torch.equal(result[0], dense[0])


def test_match_only_routed_fp32_then_single_add_and_cast():
    from benchmarks.situ_shared_output import identify, residual_match

    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    dense = graph.call_function(torch.ops.aten.clone.default, (x,))
    panel = graph.call_function(
        torch.ops.rtx_experimental.situ_panel_project.default,
        (x,) * 8 + (128, False, True, True),
    )
    cast = torch.ops.prims.convert_element_type.default
    wide = graph.call_function(cast, (dense, torch.float32))
    add = graph.call_function(torch.ops.aten.add.Tensor, (panel, wide))
    out = graph.call_function(cast, (add, torch.bfloat16))
    for node in (dense, panel, wide, add, out):
        node.meta["val"] = torch.empty(
            (32768, 768),
            device="meta",
            dtype=torch.bfloat16 if node in (dense, out) else torch.float32,
        )
    assert identify(out) == (panel, dense, wide, add)
    add.kwargs = {"alpha": 0.75}
    assert identify(out) is None
    add.kwargs = {}
    wide.args = (dense, torch.float16)
    assert identify(out) is None
    wide.args = (dense, torch.float32)
    out.args = (add, torch.float32)
    assert identify(out) is None
    out.args = (add, torch.bfloat16)
    view = graph.call_function(torch.ops.aten.reshape.default, (out, [64, 512, 768]))
    final = graph.call_function(torch.ops.aten.add.Tensor, (x, view))
    for n in (view, final, x):
        n.meta["val"] = out.meta["val"].view(64, 512, 768)
    assert residual_match(final) == (x, view, out, panel, dense, wide, add)
    final.kwargs = {"alpha": 2}
    assert residual_match(final) is None
    final.kwargs = {}
    graph.output((panel, out, final))
    assert residual_match(final) is None
    assert identify(out) is None


@pytest.mark.parametrize("vector,lanes", [(4, 32), (8, 16)])
def test_projection_epilogue_inputs_and_precision(vector, lanes):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 required")
    from benchmarks.probe_situ_h128_movement import inputs
    from rtx.experimental_situ_moe import _project_panels

    data = inputs((8, 128, 4, 512, 128), True)
    args = (*data, 128, False, True, True)
    ref = _project_panels(*args)
    dense = torch.randn_like(ref, dtype=torch.bfloat16)
    residual = torch.randn_like(dense)
    actual = _project_panels(
        *args, shared_output=dense, residual=residual, vector=vector, lanes=lanes
    )
    assert torch.equal(actual, (residual.float() + (ref + dense.float())).bfloat16())
    with pytest.raises(ValueError, match="direction"):
        _project_panels(*args, shared_dx=dense)
    with pytest.raises(ValueError, match="residual"):
        _project_panels(*args, residual=residual)
    with pytest.raises(ValueError, match="contiguous"):
        _project_panels(*args, shared_output=dense.float())


@pytest.mark.parametrize("i", [0, 1])
def test_decoder_evidence(i):
    from benchmarks import report_situ_shared_output as audit

    root = audit.exp.ROOT
    live = audit.report.load(root / f"live{i}.json")
    same = audit.report.load(root / f"res{i}.json")
    mx = audit.report.load(root / f"mx{i}.json")
    audit.check(same, live, "separate")
    audit.check(mx, live, "mx")
    for data, container, k, bad in (
        (same, same["history"]["publish"][19], 1, 0.01),
        (same, same["counts"]["publish"], "shared_output", 3),
        (same, same["checks"][2]["validation"]["publish"], 0, 3.14),
        (mx, mx["orders"], 1, "ABABABAB"),
        (mx, mx["ratios"], 1, 2.0),
        (mx, mx["phase_ms"]["publish"][1], 1, float("nan")),
    ):
        original = container[k]
        container[k] = bad
        with pytest.raises(AssertionError):
            audit.check(data, live, data["control"])
        container[k] = original
