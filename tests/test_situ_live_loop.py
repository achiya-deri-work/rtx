"""Guard order, matched validation, timing boundaries and output fidelity."""

from copy import deepcopy

import pytest
import torch

from benchmarks import report_situ_live_loop as report

task = report.task


@pytest.mark.parametrize("opt", ["muon", "adamw"])
def test_archived_arm_mapping_and_order(opt):
    data = report.load(task.ROOT / f"{opt}.json")
    report.audit(data, opt)
    assert (
        report.estimate(data, 100)["paired"]
        == report.by_clock(data, "wall_ms")["paired"]
    )
    refs = {k: report.load(v) for k, v in task.paths(opt).items()}
    for key, change in (
        ("step", 0),
        ("key", "other"),
        ("group", 2),
        ("train_ms", 0),
        ("wall_ms", 1),
    ):
        edited = deepcopy(data)
        edited["rows"][0][key] = change
        with pytest.raises(AssertionError):
            report.check_sequence(edited, refs)
    row = data["rows"][-1]
    row["tracked"]["score"][0] += 0.001
    with pytest.raises(AssertionError):
        report.check_sequence(data, refs)


def test_offsets_with_equal_means_are_detected():
    a = torch.full((16, 2), 0.5)
    b = a.clone()
    b[0, 0] += 0.25
    b[1, 0] -= 0.25
    assert torch.equal(a.mean(0), b.mean(0))
    check = task.compare_batches(a, b)
    assert check["mismatches"] == [2, 0]
    assert check["max_delta"] == [0.25, 0]
    b[2, 1] = float("nan")
    with pytest.raises(AssertionError):
        task.compare_batches(a, b)


def test_group_ratio_direction_and_target_count():
    rows = [
        {"key": k, "group": i, "wall_ms": t}
        for i, m in enumerate((110, 120, 140, 160))
        for k, t in (("mx", m), ("nv", 100))
        for _ in range(4)
    ]
    out = report.by_clock({"rows": rows, "opt": "muon"}, "wall_ms")
    assert out["paired"] == pytest.approx(1.3)
    assert out["total_ratio"] == pytest.approx(1.325)
    assert out["groups_passing"] == 2
    assert out["nv_targets_s"] == 32768000


def test_residual_readout_batches():
    from benchmarks import report_situ_readout as probe

    folder = probe.outputs.ROOT
    for opt in ("muon", "adamw"):
        for key in ("mx", "nv"):
            doc = report.load(folder / f"round_{opt}_{key}.json")
            probe.audit(doc, probe.rounding, opt, key)
            rows = [r for r in doc["rows"] if r["mode"] in ("xor", "round")]
            assert len(rows) == 6
            assert all(r["mismatches"] == [0, 0] for r in rows)
            rows[-1]["values"][0][0] += 0.125
            rows[-1]["values"][1][0] -= 0.125
            with pytest.raises(AssertionError):
                probe.audit(doc, probe.rounding, opt, key)


@pytest.mark.parametrize("mode", ["view", "xor", "round"])
def test_residual_bf16_value_preserved(mode):
    from benchmarks.probe_situ_rounding import boundary

    # Sweep all finite BF16 bit patterns including subnormals and signed zero.
    x = torch.arange(-32768, 32768, dtype=torch.int32).short().view(torch.bfloat16)
    x = x[torch.isfinite(x)]
    assert torch.equal(boundary(x, mode).view(torch.int16), x.view(torch.int16))
