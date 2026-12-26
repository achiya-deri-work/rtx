"""Check full-update timings against their exact trajectories and paired order."""

import json

import pytest

from benchmarks.report_masked_updates import CONTROL, ROOT, validate


@pytest.mark.parametrize("board", (0, 1))
@pytest.mark.parametrize("config", ("packing", "8192", "16384", "32768"))
def test_masked_update_archive(board, config):
    if config == "packing":
        path = ROOT / "packing" / f"packing{board}.json"
    else:
        path = CONTROL.parent / "stack"
        if config != "8192":
            path = path / config
        path = path / f"fast{board}.json"
    d = json.loads(path.read_bytes())
    stats, pairs = validate(d, board, config)
    assert len(stats) == len(d["setup"])
    assert len(pairs) == len(stats) * (len(stats) - 1) // 2
    # Mutations of a window's order must be caught even with identical medians.
    d["rows"][0], d["rows"][1] = d["rows"][1], d["rows"][0]
    with pytest.raises(AssertionError):
        validate(d, board, config)
    d["rows"][0], d["rows"][1] = d["rows"][1], d["rows"][0]
    if config == "8192":
        d["history"]["nv_fast"][127][0] += 0.1
    elif config == "packing":
        d["history"]["packed"][127][0] += 0.1
    else:
        d["counts"]["nv_fast"]["routed"] -= 1
    with pytest.raises(AssertionError):
        validate(d, board, config)
