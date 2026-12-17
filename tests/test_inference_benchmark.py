"""Keep the local benchmark and the published forward comparison auditable."""
import json
import statistics
from pathlib import Path

import pytest

from benchmarks.bench_attention import ORDERS, aggregate, workloads


def test_suite_coverage():
    cases = dict(workloads("broad"))
    assert len(cases) == 24
    assert set(dict(workloads("quick"))) <= cases.keys()
    assert {(c.causal, c.hq != c.hkv, c.d) for c in cases.values()} >= {
        (mask, gqa, d) for mask in (True, False) for gqa in (True, False) for d in (64, 128)
    } - {(False, True, 64)}
    assert cases["images-16"].packed and len(cases["images-16"].q_lengths) == 16


def test_published_timings_recompute():
    data = Path(__file__).resolve().parents[1] / "docs/attention_inference/forward.json"
    rows = json.loads(data.read_text())["rows"]
    assert [row["name"] for row in rows] == [name for name, _ in workloads("broad")]
    for row in rows:
        for pair in row["pairs"].values():
            assert tuple(r["order"] for r in pair["rounds"]) == ORDERS
            for r in pair["rounds"]:
                times = list(zip(r["order"], r["samples_ms"], strict=True))
                left, right = (statistics.median(t for c, t in times if c == side) for side in "AB")
                assert r["speedup"] == pytest.approx(left / right)
            assert pair["speedup"] == pytest.approx(aggregate(pair["rounds"])["speedup"])
