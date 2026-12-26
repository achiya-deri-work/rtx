"""Check private MXFP8 slot ownership and the paired E128 study guards."""

from dataclasses import replace

import pytest
import torch

from benchmarks.compare_situ_mx import mx_experts
from benchmarks.situ_mx_output import Matched, match
from rtx._moe_execution import layout, plan
from rtx.moe import _config_key

SHAPE = (32768, 768, 128, 1024, 4, 128)


@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_slot_plan(direction):
    config = mx_experts(2, 1024)
    key = _config_key(config)
    phase = "situ_product_" + direction
    normal = plan(layout(SHAPE, key, phase)[0])[0]
    slot = plan(layout(SHAPE, key, "slots_" + phase)[0])[0]
    assert slot.steps == normal.steps[:-1]
    module, name, _, args = normal.steps[-1]
    assert (module, name) == ("mxfp8_moe_token_reduce", "compile_token_reduce")
    source = args[0]
    assert slot.buffers[source].shape == (131072, 768)
    assert slot.buffers[source].dtype == torch.bfloat16
    assert slot.buffers[source].output
    assert len(slot.buffers) + 1 == len(normal.buffers)
    if direction == "forward":
        assert slot.outputs == normal.outputs[1:]
        assert slot.outputs[-1] == source
    else:
        assert slot.outputs == [source, *normal.outputs[1:]]
    with pytest.raises(ValueError, match="Slot handoff"):
        layout(
            SHAPE,
            _config_key(
                replace(config, save_expert_output=False, fuse_saved_route=False)
            ),
            "slots_" + phase,
        )


def test_match_needs_exclusive_gradient():
    graph = torch.fx.Graph()
    inputs = [graph.placeholder(f"slot{i}") for i in range(4)]
    raw = graph.call_function(
        torch.ops.rtx_study.mx_slot_reduce.default, (*inputs, False)
    )
    dense = graph.call_function(torch.ops.aten.clone.default, (inputs[0],))
    root = graph.call_function(torch.ops.aten.add.Tensor, (dense, raw))
    for n in (raw, dense, root):
        n.meta["val"] = torch.empty(32768, 768, device="meta", dtype=torch.bfloat16)
    for n in inputs:
        n.meta["val"] = torch.empty(0, device="meta")
    assert match(raw) == (root, dense, None, (raw,))
    other = graph.call_function(torch.ops.aten.clone.default, (raw,))
    assert match(raw) is None
    graph.erase_node(other)
    graph.output(root)
    rewrite = Matched(())
    rewrite(graph)
    graph.lint()
    assert rewrite.counts["mx_dx"] == 1
    assert root.target == torch.ops.rtx_study.mx_slot_add.default


def test_forward_only_matches_full_residual():
    graph = torch.fx.Graph()
    inputs = [graph.placeholder(f"arg{i}") for i in range(4)]
    dense = graph.call_function(torch.ops.aten.clone.default, (inputs[0],))
    residual = graph.placeholder("residual")
    raw = graph.call_function(
        torch.ops.rtx_study.mx_slot_reduce.default, (*inputs, True)
    )
    cast = torch.ops.prims.convert_element_type.default
    wide = graph.call_function(cast, (dense, torch.float32))
    add = graph.call_function(torch.ops.aten.add.Tensor, (raw, wide))
    narrow = graph.call_function(cast, (add, torch.bfloat16))
    view = graph.call_function(torch.ops.aten.reshape.default, (narrow, [64, 512, 768]))
    for n in (dense, narrow):
        n.meta["val"] = torch.empty(32768, 768, device="meta", dtype=torch.bfloat16)
    for n in (residual, view):
        n.meta["val"] = torch.empty(64, 512, 768, device="meta", dtype=torch.bfloat16)
    for n in inputs:
        n.meta["val"] = torch.empty(0, device="meta")
    assert match(raw) is None
    root = graph.call_function(torch.ops.aten.add.Tensor, (residual, view))
    root.meta["val"] = residual.meta["val"]
    assert match(raw) == (root, dense, residual, (view, narrow, add, wide, raw))
    more = graph.call_function(torch.ops.aten.clone.default, (view,))
    assert match(raw) is None
    graph.erase_node(more)
    graph.output(root)
    rewrite = Matched((), 8, 16)
    rewrite(graph)
    graph.lint()
    assert rewrite.counts["mx_output"] == 1
    assert root.args == (*inputs, dense, residual, 8, 16)


@pytest.mark.parametrize("vector,lanes", [(4, 32), (8, 16)])
def test_slot_reductions(vector, lanes):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 required")
    from benchmarks.situ_mx_output import reduce_slots, slot_add

    gen = torch.Generator(device="cuda").manual_seed(722)

    def bf16(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=gen)

    ids = torch.zeros(128, 1024, device="cuda", dtype=torch.int64)
    inverse = torch.randperm(ids.numel(), device="cuda", generator=gen).reshape(
        32768, 4
    )
    weights = torch.rand(128, 1024, device="cuda", generator=gen)
    dense = bf16(32768, 768)
    residual = bf16(64, 512, 768)
    args = (bf16(131072, 768), ids, inverse, weights)
    y = reduce_slots(*args, True)
    actual = slot_add(*args, dense, residual, vector, lanes)
    assert torch.equal(
        actual, (residual.float() + (y + dense.float()).view_as(residual)).bfloat16()
    )
    dx = reduce_slots(*args, False)
    assert torch.equal(slot_add(*args, dense, None, vector, lanes), dense + dx)
    with pytest.raises(ValueError, match="aligned"):
        slot_add(*args, dense[:512], None, vector, lanes)
