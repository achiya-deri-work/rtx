"""Check the paired records and the actual attention epilogue on SM120."""

import json
import math
from pathlib import Path
from statistics import median

import pytest
import torch

from benchmarks.compare_situ_backward import ORDERS

ROOT = Path("docs/nvfp4_goal/projection_direct/transfer/pipeline/attention")
PAIRS = {
    ("plain", "nv"),
    ("plain", "mx"),
    ("plain_nv", "nv_nv"),
    ("plain_mx", "mx_mx"),
    ("plain_mx", "plain_nv"),
    ("sdpa_mx", "sdpa_nv"),
    ("sdpa_nv", "plain_nv"),
    ("mx_mx", "plain_nv"),
}


@pytest.mark.parametrize("board", [0, 1])
def test_attention_cost_archive(board):
    data = json.loads((ROOT / f"attfull{board}.json").read_bytes())
    assert data["seeds"] == [742, 743, 744, 745]
    assert len(data["sdpa_rel_l2"]) == 4 and max(data["sdpa_rel_l2"]) < 0.01
    assert data["config"] == {"tile": [128, 64], "threads": 128}
    assert data["reverse"] == bool(board)
    assert data["calls_per_graph"] == 16
    pairs = data["measurements"]
    assert set(pairs) == {"-".join(p[::-1] if board else p) for p in PAIRS}
    for key, pair in pairs.items():
        meta = pair["metadata"]
        assert key == meta["A"] + "-" + meta["B"]
        assert meta["uuid"] == data["device"] and meta["shape"] == [8, 512, 8, 64]
        assert pair["gap_s"] == 4 and pair["repeats"] == 8
        assert [g["order"] for g in pair["groups"]] == list(ORDERS)
        for group in pair["groups"]:
            for arm in "AB":
                assert len(group[arm]) == 4
                assert all(math.isfinite(t) and t > 0 for t in group[arm])
        ratios = [median(g["B"]) / median(g["A"]) for g in pair["groups"]]
        assert ratios == pair["summary"]["group_b_over_a"]
        assert 1 / median(ratios) == pair["summary"]["speedup_a_over_b"]


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
def test_unchanged_attention_projection():
    from benchmarks.probe_projection_attention import _flash_attn_fwd, prepare

    cache = _flash_attn_fwd.compile_cache
    with torch.cuda.stream(torch.cuda.Stream()):
        graphs, verify, _, _keep = prepare((128, 64), 2)
        assert _flash_attn_fwd.compile_cache is cache
        assert set(graphs) >= {arm for pair in PAIRS for arm in pair}
        for seed in (931, 932):
            assert verify(seed) < 0.01
