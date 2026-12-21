"""The training profile must not double-count parallel Muon work."""

import pytest

from benchmarks.sparse_sequence_report import attach, attribute, summarize


def test_overlap_and_gap_accounting():
    rows = [
        dict(start=0, end=20, ns=0), dict(start=4, end=16, ns=0),
        dict(start=7, end=13, ns=0), dict(start=25, end=28, ns=0),
    ]
    assert attribute(rows) == 5
    assert [r["ns"] for r in rows] == [13, 5, 2, 3]


def test_counter_alignment_and_step_mean():
    def launch(name, ns):
        return dict(name=name, ns=ns, component="Muon", op=name, grid=[17, 1, 1], block=[128, 1, 1])

    a = launch("Gram", 1000)
    b = launch("Apply", 2000)
    counter = [dict(b, counters={"dram": 50, "read": 17}), dict(a, counters={"dram": 20, "read": 9})]
    attach([a, b], counter)
    assert a["counters"]["read"] == 9
    result, = summarize([[a, b], [launch("Apply", 7000)]], ["component"])
    assert result["mean_ms"] == 0.005
    assert result["dram"] == 40 and result["read"] == 26
    a["component"] = "Experts"
    with pytest.raises(ValueError, match="Unexpected counter"):
        attach([a, b], counter)


def test_optimized_view_requires_same_control():
    from benchmarks.sparse_sequence_view import render

    tables = dict(phase=[], component=[], backend=[])
    summary = {
        f"s{b}": dict(
            **tables, operation=[], events=dict(tokens=b * 7680, signature={"ids": str(b)}, ms=[[0, 1, 2, 3, 3]])
        )
        for b in (2, 4)
    }
    pairs = {
        str(b): dict(
            before=dict(signature={"ids": str(b)}),
            after=dict(breakdown=tables, operations=[], events_ms=[[0, 1, 1, 2, 2]]),
        )
        for b in (2, 4)
    }
    page = render(summary, {"traces": pairs})
    assert '"opt2":' in page and '"opt4":' in page
    pairs["4"]["before"]["signature"] = {"ids": "other"}
    with pytest.raises(ValueError, match="control checkpoint"):
        render(summary, {"traces": pairs})
