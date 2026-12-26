"""Check phase attribution, graph order and equal-shape GEMM identities."""

import json

import pytest

from benchmarks.report_situ_backward_order import ROOT, kernels, report


@pytest.mark.parametrize("device", [0, 1])
def test_tail(device):
    doc = json.loads((ROOT / f"orderpair{device}.json").read_text())
    roles = json.loads((ROOT / "capture.json").read_text())
    for k, events in doc["traces"].items():
        launches = kernels(events, roles[k])
        order = sorted(
            ("down_dw", "dx", "gate_dw", "reduce"),
            key=lambda op: launches[op + "_index"],
        )
        assert order == (
            ["down_dw", "gate_dw", "dx", "reduce"]
            if k == "staged"
            else ["down_dw", "dx", "reduce", "gate_dw"]
        )
        assert launches["down_dw_index"] == (9 if k.endswith("_first") else 16)
        with pytest.raises(AssertionError):
            kernels(events, roles[k][:2])
        with pytest.raises(AssertionError):
            kernels(events[:-1], roles[k])


def test_scores(tmp_path):
    for path in ROOT.glob("*.json"):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    report(tmp_path)
    for filename in ("timing.csv", "residency.csv", "launches.csv"):
        assert (tmp_path / filename).read_bytes() == (ROOT / filename).read_bytes()
