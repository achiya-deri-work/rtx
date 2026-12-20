"""Whole-step budget selection and selective pre-norm recomputation."""

import pytest
import torch

from rtx.autotune import TrainingMeasurement, select_training_plan
from rtx.training_memory import shared_mlp_config
from tests.test_mxfp8_self_attention import _check, cuda


def test_budget_and_ties():
    small = TrainingMeasurement("serial", 100, 200, (1, 1, 3))
    fast = TrainingMeasurement("overlap", 200, 300, (1.98,))
    rows = [small, fast]
    assert select_training_plan(rows, 199) is None
    assert select_training_plan(rows, 300) == fast
    assert select_training_plan(reversed(rows), 300, reserve_bytes=1) == small
    assert select_training_plan(rows, 300, throughput_tolerance=0.02) == small
    with pytest.raises(ValueError, match="duplicate"):
        select_training_plan([small, small], 1000)
    for sample in ((), (float("nan"),), (0,), (-1,), (True,)):
        with pytest.raises(ValueError):
            TrainingMeasurement("a", 1, 1, sample)
    for option in (
        {"reserve_bytes": -1},
        {"throughput_tolerance": 1},
        {"throughput_tolerance": float("nan")},
    ):
        with pytest.raises(ValueError):
            select_training_plan(rows, 300, **option)


def test_shared_scratch():
    config = shared_mlp_config(16384, 1536, 3072, 1536)
    assert not config.backward_overlap
    assert config.gate_backward.operand_storage == "serial_reuse"
    assert config.down_backward.operand_storage == "serial_reuse_partials"
    for leg in (config.gate_backward, config.down_backward):
        assert leg.stream_schedule == "single"
        assert leg.quant_schedule == "per_matmul"
    with pytest.raises(ValueError):
        shared_mlp_config(1, 123, 432, 123)


@cuda
@pytest.mark.parametrize(
    "mode,control", [("selective_o", "packed"), ("selective_saved", "packed_saved"), ("reuse_o", "packed")]
)
def test_compiled_checkpoint(mode, control):
    from benchmarks.packed_training_memory import Stack
    from benchmarks.train_packed_stack import Geometry

    torch.manual_seed(73)
    geom = Geometry(4, 4, 64, 1, 2048, 1024, False)
    model = Stack(geom, mode).cuda()
    layer = model.blocks[0]
    x = torch.randn(2048, 256, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    dy = torch.randn_like(x)
    angle = torch.randn(2048, 32, device="cuda")
    s, c = angle.sin(), angle.cos()
    cu = torch.tensor([0, 1, 1024, 2048], device="cuda", dtype=torch.int32)

    def run(policy):
        y = model.call(layer, x, cu, s, c, policy)
        return (y, *torch.autograd.grad(y, (x, *layer.parameters()), dy))

    model.call(layer, x, cu, s, c, mode)  # skipped backward
    _check(run(mode), run(control))
    count = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    cu.copy_(cu.new_tensor([0, 753, 1419, 2048]))
    _check(run(mode), run(control))
    assert count == torch._dynamo.utils.counters["stats"]["unique_graphs"]


def test_screen_uses_total_footprint_and_matching_inputs():
    from benchmarks.tune_training_memory import report

    row = {
        "model": {"tokens": 100, "depth": 3},
        "before": "GPU-a, 2",
        "after": "GPU-a, 3",
        "torch": "v",
        "init": "i",
        "parameters": 200,
        "batch": "b",
        "peak": 10,
        "reserved": 15,
        "external": 5,
        "mode": "a",
        "times": [1.0],
    }
    other = dict(row, model={"tokens": 200, "depth": 3}, times=[3.0], reserved=20, batch="c")
    miss, small, both = report([row, other], [20, 21, 26], reserve_bytes=1)
    assert miss["selected"] is None
    assert small["largest"]["tokens"] == 100
    assert both["selected"]["tokens"] == 100 and both["largest"]["tokens"] == 200
    for mismatch in [{"batch": "x"}, {"torch": "another"}, {"before": "GPU-b", "after": "GPU-b"}]:
        with pytest.raises(ValueError):
            report([row, dict(row, mode="b", **mismatch)], [100])
