"""Check the narrow gradient reuse rule without compiling a CUDA graph."""

import pytest
import torch

from benchmarks.situ_share_dy import ShareGradient
from rtx import experimental_mxfp8_glu, experimental_situ_eden, experimental_situ_moe  # noqa: F401


def build(x, *, modify=False):
    g = torch.fx.Graph()
    source = g.placeholder("dy")
    source.meta["val"] = x
    convert = torch.ops.prims.convert_element_type.default
    up = g.call_function(convert, (source, torch.float32))
    pre = g.call_function(torch.neg, (up,)) if modify else up
    cast = g.call_function(convert, (pre, torch.bfloat16))
    cast.meta["val"] = torch.empty(x.shape, dtype=torch.bfloat16)
    ops = torch.ops.rtx_experimental
    readers = [
        g.call_function(op.default, (cast,))
        for op in (ops.situ_dual_peaks, ops.situ_token_dw, ops.situ_scatter_dy)
    ]
    mx = g.call_function(ops.mx_glu_adjoint.default, (source, source, source, cast))
    return g, source, up, cast, readers, mx


def test_shared_dy_keeps_unrelated_cast_and_real_fp32_use():
    g, src, up, cast, readers, mx = build(torch.randn(8, 32, dtype=torch.bfloat16))
    other = g.call_function(torch.sin, (cast,))
    g.output((*readers, mx, up, other))
    rewrite = ShareGradient()
    rewrite(g)
    g.lint()
    assert all(n.args[0] is src for n in readers)
    assert mx.args[3] is src and other.args[0] is cast
    assert len(up.users) == 2
    assert rewrite.counts.total() == 4


def test_dead_cast_removal_and_idempotence():
    g, _, up, cast, readers, mx = build(torch.randn(8, 32, dtype=torch.bfloat16))
    g.output((*readers, mx))
    rewrite = ShareGradient()
    rewrite(g)
    rewrite(g)
    g.lint()
    assert up not in g.nodes and cast not in g.nodes
    assert rewrite.counts.total() == 4


@pytest.mark.parametrize("case", ["float", "strided", "offset", "math", "missing"])
def test_never_skip_real_conversions(case):
    x = torch.randn(8, 32, dtype=torch.bfloat16)
    if case == "float":
        x = x.float()
    if case == "strided":
        x = x.T
    if case == "offset":
        x = x[1:]
    g, src, _, cast, readers, mx = build(x, modify=case == "math")
    if case == "missing":
        src.meta.clear()
    g.output((*readers, mx))
    rewrite = ShareGradient()
    rewrite(g)
    g.lint()
    assert not rewrite.counts
    assert all(n.args[0] is cast for n in readers) and mx.args[3] is cast


def test_preserve_fp32_moe_input_after_sharing_mx_gradient():
    g, src, up, cast, readers, mx = build(torch.randn(8, 32, dtype=torch.bfloat16))
    for node in readers:
        g.erase_node(node)
    g.output((mx, up))
    ShareGradient()(g)
    g.lint()
    assert mx.args[3] is src and cast not in g.nodes and up in g.nodes


def test_restore_pass_on_error():
    from torch._inductor import config

    from benchmarks.situ_share_dy import share_gradient

    previous = config.fx_graph_cache
    with (
        pytest.raises(RuntimeError, match="Incomplete gradient sharing"),
        share_gradient(),
    ):
        assert isinstance(config.post_grad_custom_pre_pass, ShareGradient)
    assert config.post_grad_custom_pre_pass is None
    assert config.fx_graph_cache is previous
