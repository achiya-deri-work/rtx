"""Masked-byte stack checks and ordered lookup tests."""

import csv
import json
from pathlib import Path
from statistics import median

import pytest
import torch

from benchmarks.report_masked_profile import interval
from benchmarks.trace_e32_stack import archived_run

ROOT = Path(__file__).resolve().parents[1] / "docs/nvfp4_goal/masked_e32/profile"


def test_overlap():
    times, gap = interval([(0, 0, 4), (1, 2, 10), (2, 13, 14)])
    assert times == [3, 7, 1] and gap == 3


@pytest.mark.parametrize("board", [0, 1])
def test_update_record(board):
    doc, args = archived_run(board, masked=True)
    assert args.masked_bytes and args.cached_router and args.tokens == 8192
    assert args.repeats * 16 + 12 == doc["steps"]
    with (ROOT / "timings.csv").open() as f:
        rows = [row for row in csv.DictReader(f) if row["optimizer"] == doc["opt"]]
    for arm in ("mx", "publish"):
        samples = [row for row in rows if row["arm"] == arm]
        assert [int(r["step"]) for r in samples] == list(range(13, 25))
        for r in samples:
            assert float(r["graph_ms"]) == pytest.approx(
                sum(
                    float(v)
                    for k, v in r.items()
                    if k.endswith("_ms") and k != "graph_ms"
                )
            )
            assert all(
                float(r[k]) > 0
                for k in ("embedding_dw_ms", "optimizer_tail_ms", "sdpa_ms", "quota_ms")
            )
    record = json.loads((ROOT / f"bidishared{board}.json").read_text())
    assert record["stack"] == doc["stack"] and record["task"] == doc["task"]
    assert [r["steps"] for r in record["checks"]] == [12, 524]
    t = record["timing"]
    assert [g["order"] for g in t["groups"]] == [
        "ABBABAAB",
        "BAABABBA",
        "BAABABBA",
        "ABBABAAB",
    ]
    assert t["metadata"]["A"] == record["stack"]["sharednv"]
    assert t["metadata"]["B"]["gu_dw_tile"] == "64x64"
    ratios = [median(g["B"]) / median(g["A"]) for g in t["groups"]]
    assert t["summary"]["speedup_a_over_b"] == pytest.approx(1 / median(ratios))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("width", [512, 768, 1024])
def test_ordered_mask_including_empty_and_collapsed_ids(width):
    from benchmarks.masked_embedding import MaskedLookup

    torch.manual_seed(56)
    w = torch.randn(258, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ids = torch.randint(0, 258, (3, 512), device="cuda")
    dy = torch.randn(3, 512, width, device="cuda", dtype=w.dtype)
    for n_mask in [0, 1232, 1536]:
        ids.view(-1)[:n_mask] = 257
        got = torch.autograd.grad(MaskedLookup.apply(ids, w), w, dy)[0]
        # A CPU index_add traverses source rows in order with FP32 addition.
        ref = torch.zeros(w.shape).index_add_(
            0, ids.flatten().cpu(), dy.cpu().float().flatten(0, 1)
        )
        assert torch.equal(got.cpu(), ref.bfloat16())
