"""Rebuild the transfer screen and enforce its matched setup and timing boundaries."""

import json
from collections import Counter

import pytest
import torch

from benchmarks import report_situ_pool as report
from benchmarks import screen_situ_pool as screen
from benchmarks import situ_pool_overlap as ops


@pytest.mark.parametrize(
    "variant", ["tile+row", "current+hidden", "hidden+weight", "s512"]
)
def test_reject_conflicting_pool_schedules(variant):
    with pytest.raises(ValueError):
        ops.rewrite(torch.fx.Graph(), variant, Counter())


@pytest.mark.parametrize(
    "keys", [[], ["hidden"], ["current", "current"], ["current", "invalid"]]
)
def test_control_first(keys):
    with pytest.raises(ValueError):
        screen.run(64, keys)


def test_pool_reports(tmp_path):
    for i in range(2):
        path = report.ROOT / f"screen{i}.json"
        (tmp_path / path.name).write_bytes(path.read_bytes())
    report.report(tmp_path)
    assert (report.ROOT / "results.csv").read_bytes() == (
        tmp_path / "results.csv"
    ).read_bytes()
    doc = json.loads((tmp_path / "screen0.json").read_text())
    doc["ms"]["row"][3][3] += 1
    with pytest.raises(AssertionError):
        list(report.audit(doc, 0))


@pytest.mark.parametrize("e,c,r,d,h", report.SHAPES)
def test_pool_layout(e, c, r, d, h):
    n = e * c // r
    with torch.device("meta"):
        g = torch.empty(n, d)
        result = ops.fake_dy(
            g,
            torch.empty(n, r, dtype=torch.long),
            torch.empty(e * c, dtype=torch.int32),
            torch.empty(128),
            e,
            True,
            0,
        )
    assert [tuple(x.shape) for x in result] == [
        (e * c, d // 2),
        (n, d // 16),
        (e * d, c // 2),
        (e * d, c // 16),
    ]
    assert [x.dtype for x in result] == [
        torch.uint8,
        torch.bfloat16,
        torch.uint8,
        torch.bfloat16,
    ]
