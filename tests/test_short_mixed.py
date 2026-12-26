"""Validate mixed placement boundaries and the two short prefill protocols."""

import numpy as np
import pytest
import torch
from torch import nn

from benchmarks import prefill_short_inputs as inputs
from benchmarks import prefill_short_mixed as trial
from benchmarks import report_short_inputs as varied
from benchmarks import report_short_mixed as quality


class FakeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(2, 2)
        self.lm_head = nn.Linear(2, 2, bias=False)
        self.lm_head.weight = self.embed_tokens.weight
        self.layers = nn.ModuleList()
        for _ in range(4):
            block = nn.Module()
            block.self_attn = nn.Module()
            block.self_attn.qkv_proj = nn.Identity()
            block.self_attn.out_proj = nn.Identity()
            block.mlp = nn.Identity()
            self.layers.append(block)


@pytest.mark.parametrize(
    "name,mx_qkv,mx_out,mx_experts,bf_count",
    [
        ("qkv", 1, 0, 0, 0),
        ("attention", 4, 4, 0, 0),
        ("last_qkv", 1, 0, 1, 0),
        ("attention_last", 4, 4, 1, 0),
        ("bf_attention", 0, 0, 0, 8),
    ],
)
def test_mixed_membership(name, mx_qkv, mx_out, mx_experts, bf_count):
    nv, mx, bf = FakeNet(), FakeNet(), FakeNet()
    net = trial.compose(nv, mx, bf, name)
    assert (
        net.lm_head.weight is net.embed_tokens.weight
        and net.lm_head.weight is not nv.lm_head.weight
    )
    for idx, layer in enumerate(net.layers):
        assert layer.mlp is (mx if idx >= 4 - mx_experts else nv).layers[idx].mlp
        for role, count in zip(trial.ROLES, (mx_qkv, mx_out), strict=True):
            wanted = bf if bf_count else mx if idx >= 4 - count else nv
            assert getattr(layer.self_attn, role) is getattr(
                wanted.layers[idx].self_attn, role
            )
    with pytest.raises(ValueError):
        trial.compose(nv, mx, bf, "bad")


def test_cycle_inputs():
    rows = torch.arange(16)
    buf = torch.empty((), dtype=torch.int64)
    read = []

    class Graph:
        def replay(self):
            read.append(buf.item())

    replay = inputs.Cycle((Graph(), buf), rows)
    for _ in range(32):
        replay.replay()
    assert read == list(range(16)) * 2 and replay.index == 0


def test_window_intervals():
    values = np.broadcast_to(np.array([[-0.125, 0.25]]), (1024, 1, 2))
    assert np.array_equal(
        quality.uncertainty(values), np.broadcast_to(values[0], (2, 1, 2))
    )


@pytest.mark.parametrize("i", [0, 1])
def test_measurements(i):
    raw = quality.load(trial.ROOT, f"run{i}")
    quality.check(raw, i)
    for ref in ("nv", "mx"):
        for row in raw["timings"][ref]:
            assert quality.paired(row, i)["speed"] > 0
    rotated = quality.load(trial.ROOT, f"inputs{i}")
    rows, summary = varied.check(rotated, raw, i)
    assert len(rows) == 48 and len(summary) == 12
    rotated["timings"][0]["samples"][0]["arm"] = "invalid"
    with pytest.raises(ValueError, match="order"):
        varied.check(rotated, raw, i)
    raw["captures"]["128"]["attention_last"]["loss"] += 1e-4
    with pytest.raises(AssertionError):
        quality.check(raw, i)
