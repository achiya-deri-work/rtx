"""Rebuild E32 results and reject stale schedules and unbalanced controls."""

import pytest
import torch

from benchmarks import report_situ_e32_tail as report
from benchmarks import situ_e32_tail as tail

root = report.task.ROOT


def test_rebuild(tmp_path):
    for p in root.glob("*.json"):
        (tmp_path / p.name).write_bytes(p.read_bytes())
    report.report(tmp_path)
    for name in ("timing", "overlap", "screens", "packing", "balanced", "clipping"):
        p = root / f"{name}.csv"
        assert (tmp_path / p.name).read_bytes() == p.read_bytes()


@pytest.mark.parametrize("field", ["plan", "construction", "trial"])
def test_wrong_protocol(field):
    d = report.old.load(root, "mirror0")
    if field == "plan":
        d["tail_plan"] = report.task.PLANS[5]
    elif field == "construction":
        d["setup_s"] = dict(reversed(d["setup_s"].items()))
    else:
        d["groups"][0][0]["key"] = "unknown"
    with pytest.raises(AssertionError):
        list(report.timing(d, 0, 0, "mirror"))


def test_overlap():
    doc = report.old.load(root, "trace0")
    original, new = report.traces(doc, 0, doc["device"])
    assert original["overlap_combine"] == original["overlap_dx"] == 0
    assert new["overlap_combine"] > 0 and new["overlap_dx"] > 0
    for event in doc["arms"][report.task.PLANS[0]]["windows"][0]:
        event[1] = 0
    with pytest.raises(AssertionError):
        list(report.traces(doc, 0, doc["device"]))


def test_each_slot_required():
    uuid = report.old.load(root, "pair0")["device"]
    weights = list(report.packing(root, 0, uuid))
    results = list(report.balanced(weights))
    assert len(results) == 2 * 3 * 5
    assert all(0 <= r["groups_faster"] <= 12 for r in results)
    with pytest.raises(AssertionError):
        list(report.balanced(weights[1:]))


@pytest.mark.parametrize("n", [16384, 32768])
def test_tail_fake(n):
    q = torch.empty(n, 128, dtype=torch.uint8, device="meta")
    inputs = [
        q,
        torch.empty(16384, 128, dtype=q.dtype, device="meta"),
        None,
        None,
        None,
    ]
    routes = [
        torch.empty(32, n // 32, dtype=torch.int32, device="meta"),
        torch.empty(32, n // 32, device="meta"),
        torch.empty(n // 4, 4, dtype=torch.int32, device="meta"),
    ]
    dx, dw = tail.fake_joined(inputs, [], routes, "x_0_128")
    assert dx.shape == (n // 4, 512) and dw.shape == (8192, 512)
    assert dx.dtype == dw.dtype == torch.bfloat16
